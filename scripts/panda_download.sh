#!/usr/bin/env bash
# PANDA（Prostate cANcer graDe Assessment，Kaggle 竞赛数据）子集下载脚本（任务书 36，06 §19.2 L9）。
#
# 由**用户**在 gpu-server 上、`/start` 之前、tmux 里手动运行；Claude Code 运行期不联网（CLAUDE.md）。
# 步骤说明与验证在 docs/human-todo-36.md。只依赖 bash + coreutils + kaggle CLI（`pip install kaggle`）。
#
# 凭证（10-12 改）：新格式 ~/.kaggle/access_token（一串 token）或旧格式 kaggle.json 都认，见 need_cli。
#
# 用法（三段，可反复运行，已下好的文件自动跳过）：
#   bash scripts/panda_download.sh init    # 下 train.csv，确定性抽出池名单 pool.csv（Radboud，ISUP 1–5 各 200 张 + 5 张 Karolinska 探针片）
#   bash scripts/panda_download.sh test    # 只下池里第一张的图 + mask，验证 CLI / 凭证 / 文件格式
#   bash scripts/panda_download.sh all     # 下整个池（≈ 1,005 对，估 50–60 GB，1–4 h），写 manifest.csv
#   bash scripts/panda_download.sh status  # 看进度 / 汇总
#
# 为什么是「池 1,000 张」而不是直接 500：选 500 张要先看 mask 里癌区占组织的比例，而 mask 要先下；
# 多下 500 张（≈ 25 GB）换来 Claude Code 不用在中途停下来等人再下一批（06 §19.2 L9）。
#
# 产出（都在 $PANDA_ROOT，默认 ~/data/panda —— 数据盘，不进仓库）：
#   train.csv                 Kaggle 原表：image_id,data_provider,isup_grade,gleason_score
#   pool.csv                  池名单：image_id,data_provider,isup_grade,gleason_score,role(pool|probe)
#   train_images/<id>.tiff    图（Kaggle 原名，不改）
#   train_label_masks/<id>_mask.tiff   mask
#   manifest.csv              每张一行：image_id,role,image_bytes,mask_bytes,status(ok|no_mask|fail)
#   download.log              追加日志
set -u

COMP="prostate-cancer-grade-assessment"
PANDA_ROOT="${PANDA_ROOT:-$HOME/data/panda}"
PER_GRADE="${PER_GRADE:-200}"          # Radboud 每个 ISUP 档位抽几张（1–5 共 5 档 → 1,000）
PROBE_KAROLINSKA="${PROBE_KAROLINSKA:-5}"   # 另抽几张 Karolinska 只做分辨率探针（任务书 36 步骤 A），不进 500
SLEEP_BETWEEN="${SLEEP_BETWEEN:-1}"    # 每个文件之间歇几秒（对 Kaggle 礼貌一点，也避开限速）
RETRIES=(10 30 60 120 300)             # 失败后重试的等待秒数（5 次）
SEED_SRC="panda-36"                    # shuf 的确定性随机源：同一名单在任何机器上重现

IMG_DIR="$PANDA_ROOT/train_images"
MASK_DIR="$PANDA_ROOT/train_label_masks"
LOG="$PANDA_ROOT/download.log"
MANIFEST="$PANDA_ROOT/manifest.csv"

mkdir -p "$PANDA_ROOT" || { echo "建不了 $PANDA_ROOT"; exit 1; }   # 必须在第一次写日志之前（10-12 修：之前 init 前就 tee 日志报错）
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "!!! $*"; exit 1; }

need_cli() {
  command -v kaggle >/dev/null 2>&1 || die "找不到 kaggle 命令：先 'conda activate historl && pip install -U kaggle'（human-todo-36 §2）"
  # 凭证：Kaggle 现在有两种格式，任一种在就行。这里只检查「存在」，从不读内容（CLAUDE.md：密钥不 cat 不 echo）。
  #   新格式（2025 起官方推荐）：一串 token，放 ~/.kaggle/access_token（可带 .txt）或 export KAGGLE_API_TOKEN；需要 CLI ≥ 1.8
  #   旧格式（legacy）：~/.kaggle/kaggle.json 或 ~/.config/kaggle/kaggle.json（{"username","key"}），或 export KAGGLE_USERNAME + KAGGLE_KEY
  local kind=""
  if [ -s "$HOME/.kaggle/access_token" ] || [ -s "$HOME/.kaggle/access_token.txt" ] || [ -n "${KAGGLE_API_TOKEN:-}" ]; then kind="token"
  elif [ -s "$HOME/.kaggle/kaggle.json" ] || [ -s "${XDG_CONFIG_HOME:-$HOME/.config}/kaggle/kaggle.json" ] \
       || { [ -n "${KAGGLE_USERNAME:-}" ] && [ -n "${KAGGLE_KEY:-}" ]; }; then kind="legacy"
  else
    die "没有 Kaggle 凭证：把网页上复制的 token 存进 ~/.kaggle/access_token 并 chmod 600（human-todo-36 §2）"
  fi
  if [ "$kind" = "token" ]; then
    local v; v="$(kaggle --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1)"
    if [ -z "$v" ] || [ "$(printf '%s\n%s\n' 1.8 "$v" | sort -V | head -1)" != "1.8" ]; then
      die "kaggle CLI 版本 ${v:-未知} 太旧，不认 access_token 新格式：'pip install -U kaggle'（需 ≥ 1.8）"
    fi
  fi
}

# 剩余空间检查：按「已下文件的平均大小 × 还没下的张数」估还要多少，加上 36 之后要用的 60 GB 余量。
# 不靠事先估的 50–60 GB —— 用实测平均数，估错了也能在开始前停下，而不是下到一半把盘写满。
check_space() {
  local avail_kb need_kb avg_kb left n_done
  avail_kb=$(df -P "$PANDA_ROOT" | awk 'NR==2{print $4}')
  n_done=$(awk -F, 'NR>1 && $5=="ok"' "$MANIFEST" 2>/dev/null | wc -l)
  left=$(( $(wc -l < "$PANDA_ROOT/pool.csv") - 1 - n_done ))
  if [ "$n_done" -gt 0 ]; then
    avg_kb=$(awk -F, 'NR>1 && $5=="ok"{b+=$3+$4; n++} END{printf "%d", b/n/1024}' "$MANIFEST")
  else
    avg_kb=$((80*1024))          # 还没有实测：按每对 80 MB 的保守上限估
  fi
  need_kb=$(( left * avg_kb + 60*1024*1024 ))
  log "空间：可用 $((avail_kb/1024/1024)) GB；每对实测平均 $((avg_kb/1024)) MB × 剩 $left 对 + 60 GB 余量 = 需 $((need_kb/1024/1024)) GB"
  [ "$avail_kb" -ge "$need_kb" ] || die "空间不够：先 'PER_GRADE=150 bash scripts/panda_download.sh init' 缩小池子（已下的不重下），或腾空间"
}

# 下载竞赛里的一个文件到目录；成功返回 0。Kaggle 偶尔把单文件打成 .zip 送来，解开。
# 失败分两类：404 / 403 一类（文件不存在或没接受规则）不重试；其余（网络、429 限速、5xx）按 RETRIES 重试。
fetch_one() {
  local rel="$1" dir="$2" base out tmp_err rc i
  base="$(basename "$rel")"
  out="$dir/$base"
  if [ -s "$out" ]; then return 0; fi          # 已有非空文件：跳过（断点续传的全部逻辑就这一行）
  mkdir -p "$dir"
  tmp_err="$(mktemp)"
  for i in $(seq 0 ${#RETRIES[@]}); do
    if kaggle competitions download -c "$COMP" -f "$rel" -p "$dir" -q >"$tmp_err" 2>&1; then
      if [ -s "$dir/$base.zip" ]; then unzip -oq "$dir/$base.zip" -d "$dir" && rm -f "$dir/$base.zip"; fi
      # 某些版本的 CLI 会连子目录一起建（dir/train_images/<id>.tiff）：挪成平铺
      if [ ! -s "$out" ] && [ -s "$dir/$rel" ]; then mv "$dir/$rel" "$out"; fi
      if [ -s "$out" ]; then rm -f "$tmp_err"; return 0; fi
      log "下载命令成功但文件不在：$rel（目录里有：$(ls "$dir" | grep -F "$base" | tr '\n' ' ')）"
    else
      rc=$?
      if grep -qiE '404|not found' "$tmp_err"; then log "404 $rel"; rm -f "$tmp_err"; return 44; fi
      if grep -qiE '403|forbidden|accept.*rules|must accept' "$tmp_err"; then
        log "403 $rel —— 多半是没在网页上接受竞赛规则（human-todo-36 §1）"; cat "$tmp_err" | tail -3 | tee -a "$LOG"; rm -f "$tmp_err"; return 43
      fi
      log "失败 rc=$rc $rel：$(tail -1 "$tmp_err")"
    fi
    if [ "$i" -lt "${#RETRIES[@]}" ]; then log "  等 ${RETRIES[$i]} s 后重试（第 $((i+1)) 次）"; sleep "${RETRIES[$i]}"; fi
  done
  rm -f "$tmp_err"
  return 1
}

magic() { head -c 4 "$1" 2>/dev/null | od -An -tx1 | tr -d ' \n'; }   # 文件前 4 字节，十六进制

is_tiff() {  # TIFF 魔数：经典 TIFF（II*\0 小端 / MM\0* 大端）或 BigTIFF（II+\0 / MM\0+，> 4 GB 的大图用）
  case "$(magic "$1")" in 49492a00|4d4d002a|49492b00|4d4d002b) return 0 ;; *) return 1 ;; esac
}

# 10-12 加：新版 kaggle CLI 有时把单文件压成 zip / gzip 送来，却**仍用原文件名**（xxx.tiff 其实是 zip）。
# 按魔数而不是扩展名判断，是压缩包就就地解开；解不出 TIFF 就原样留着交给 is_tiff 判失败。
unwrap() {
  local f="$1" dir tmpd inner
  dir="$(dirname "$f")"
  case "$(magic "$f")" in
    504b0304)   # PK\3\4 = zip
      tmpd="$(mktemp -d "$dir/.unz.XXXX")"
      if unzip -oq "$f" -d "$tmpd"; then
        inner="$(find "$tmpd" -type f -size +0 | head -1)"
        [ -n "$inner" ] && mv -f "$inner" "$f" && log "  （收到的是 zip 包，已解开：$(basename "$f")）"
      fi
      rm -rf "$tmpd" ;;
    1f8b*)      # gzip
      if gzip -dc "$f" > "$f.tmp"; then mv -f "$f.tmp" "$f"; log "  （收到的是 gzip，已解开：$(basename "$f")）"; else rm -f "$f.tmp"; fi ;;
  esac
}

# 不是 TIFF 时不再直接删：挪到 _bad/ 留证据，并把魔数和 `file` 的判断写进日志，方便看到底收到了什么
quarantine() {
  local f="$1" bad="$PANDA_ROOT/_bad"
  [ -f "$f" ] || return 0
  mkdir -p "$bad"
  log "  $(basename "$f")：$(stat -c %s "$f") 字节，前 4 字节 $(magic "$f")，file 说：$(file -b "$f" 2>/dev/null | cut -c1-80)"
  mv -f "$f" "$bad/"
}

cmd_init() {
  need_cli
  mkdir -p "$PANDA_ROOT"
  log "== init：PANDA_ROOT=$PANDA_ROOT → 实际在 $(readlink -f "$PANDA_ROOT")，所在盘 $(df -P "$PANDA_ROOT" | awk 'NR==2{print $1" 挂在 "$6"，可用 "int($4/1024/1024)" GB"}')"
  fetch_one "train.csv" "$PANDA_ROOT" || die "train.csv 下不下来，先按 human-todo-36 §1–§3 检查凭证与规则"
  local n; n=$(($(wc -l < "$PANDA_ROOT/train.csv") - 1))
  log "train.csv：$n 行（预期 10,616）"
  head -1 "$PANDA_ROOT/train.csv" | grep -q '^image_id,data_provider,isup_grade,gleason_score' || die "train.csv 列名不是预期的 image_id,data_provider,isup_grade,gleason_score——Kaggle 改了格式，停下来告诉 Claude"
  # 池：Radboud、ISUP 1–5 各 PER_GRADE 张；每档内按确定性随机顺序取前 N 张（shuf 的随机源固定 → 名单可重现）
  {
    echo "image_id,data_provider,isup_grade,gleason_score,role"
    for g in 1 2 3 4 5; do
      awk -F, -v g="$g" 'NR>1 && $2=="radboud" && $3==g' "$PANDA_ROOT/train.csv" \
        | shuf --random-source=<(yes "$SEED_SRC") | head -n "$PER_GRADE" | sed 's/$/,pool/'
    done
    awk -F, 'NR>1 && $2=="karolinska" && $3>=1' "$PANDA_ROOT/train.csv" \
      | shuf --random-source=<(yes "$SEED_SRC") | head -n "$PROBE_KAROLINSKA" | sed 's/$/,probe/'
  } > "$PANDA_ROOT/pool.csv"
  log "pool.csv：$(($(wc -l < "$PANDA_ROOT/pool.csv") - 1)) 张（Radboud 各档：$(awk -F, 'NR>1&&$5=="pool"{c[$3]++} END{for(g=1;g<=5;g++) printf "%s ", c[g]+0}' "$PANDA_ROOT/pool.csv")；Karolinska 探针 $PROBE_KAROLINSKA）"
  log "下一步：bash scripts/panda_download.sh test"
}

download_pair() {  # $1 = image_id；写 manifest 一行
  local id="$1" role="$2" st ib mb rc
  fetch_one "train_images/$id.tiff" "$IMG_DIR"; rc=$?
  if [ $rc -ne 0 ]; then echo "$id,$role,0,0,fail" >> "$MANIFEST"; return 1; fi
  sleep "$SLEEP_BETWEEN"
  fetch_one "train_label_masks/${id}_mask.tiff" "$MASK_DIR"; rc=$?
  ib=$(stat -c %s "$IMG_DIR/$id.tiff")
  if [ $rc -eq 44 ]; then st="no_mask"; mb=0                      # Kaggle 公开说明：约 100 张没有 mask，正常
  elif [ $rc -ne 0 ]; then st="fail"; mb=0
  else st="ok"; fi
  unwrap "$IMG_DIR/$id.tiff"
  [ "$st" = "ok" ] && unwrap "$MASK_DIR/${id}_mask.tiff"
  ib=$(stat -c %s "$IMG_DIR/$id.tiff")
  [ "$st" = "ok" ] && mb=$(stat -c %s "$MASK_DIR/${id}_mask.tiff")
  if ! is_tiff "$IMG_DIR/$id.tiff" || { [ "$st" = "ok" ] && ! is_tiff "$MASK_DIR/${id}_mask.tiff"; }; then
    log "不是 TIFF：$id —— 挪到 $PANDA_ROOT/_bad/ 留证据，下次 all 会重下"
    is_tiff "$IMG_DIR/$id.tiff" || quarantine "$IMG_DIR/$id.tiff"
    [ "$st" = "ok" ] && { is_tiff "$MASK_DIR/${id}_mask.tiff" || quarantine "$MASK_DIR/${id}_mask.tiff"; }
    st="fail"
  fi
  echo "$id,$role,$ib,$mb,$st" >> "$MANIFEST"
  sleep "$SLEEP_BETWEEN"
  [ "$st" != "fail" ]
}

cmd_test() {
  need_cli
  [ -s "$PANDA_ROOT/pool.csv" ] || die "先跑 init"
  local id; id="$(awk -F, 'NR==2{print $1}' "$PANDA_ROOT/pool.csv")"
  log "== test：下第一张 $id 的图 + mask"
  [ -f "$MANIFEST" ] || echo "image_id,role,image_bytes,mask_bytes,status" > "$MANIFEST"
  sed -i "/^$id,/d" "$MANIFEST"     # 10-13 修：先删这张的旧行，否则失败的 test 留下的 fail 行会和之后的 ok 行并存
  download_pair "$id" pool || die "测试下载失败，看 $LOG 最后几行"
  log "OK：$(ls -la "$IMG_DIR/$id.tiff" "$MASK_DIR/${id}_mask.tiff" | awk '{print $5, $9}')"
  check_space
  log "下一步：tmux 里 bash scripts/panda_download.sh all"
}

cmd_all() {
  need_cli
  [ -s "$PANDA_ROOT/pool.csv" ] || die "先跑 init"
  [ -f "$MANIFEST" ] || echo "image_id,role,image_bytes,mask_bytes,status" > "$MANIFEST"
  local total done_n=0 fail_n=0 id role
  total=$(($(wc -l < "$PANDA_ROOT/pool.csv") - 1))
  check_space
  log "== all：$total 张，已完成的会跳过；磁盘可用 $(df -h "$PANDA_ROOT" | awk 'NR==2{print $4}')"
  while IFS=, read -r id _ _ _ role; do
    [ "$id" = "image_id" ] && continue
    # manifest 里已 ok / no_mask 的跳过；fail 的重试（从 manifest 删掉旧行）
    if grep -q "^$id,.*,\(ok\|no_mask\)$" "$MANIFEST"; then done_n=$((done_n+1)); continue; fi
    sed -i "/^$id,/d" "$MANIFEST"
    if download_pair "$id" "$role"; then done_n=$((done_n+1)); else fail_n=$((fail_n+1)); fi
    if [ $(( (done_n + fail_n) % 25 )) -eq 0 ]; then
      log "进度 $done_n / $total 完成，$fail_n 失败；已用 $(du -sh "$PANDA_ROOT" 2>/dev/null | cut -f1)；可用 $(df -h "$PANDA_ROOT" | awk 'NR==2{print $4}')"
    fi
    if [ "$(df -P "$PANDA_ROOT" | awk 'NR==2{print $4}')" -lt $((60*1024*1024)) ]; then
      die "数据盘可用 < 60 GB，停下（任务书 36 之后的特征缓存与 run 还要 ≈ 15 GB；也给别的数据留余量）"
    fi
    if [ $(( (done_n + fail_n) % 100 )) -eq 0 ]; then check_space; fi   # 每 100 对按实测平均重估一次
  done < "$PANDA_ROOT/pool.csv"
  cmd_status
}

cmd_status() {
  [ -f "$MANIFEST" ] || { echo "还没开始（没有 manifest.csv）"; return; }
  # 同一 id 有多行时只留最后一行（最后一次下载的结果），并把 manifest 就地清理掉重复
  awk -F, 'NR==1{h=$0; next} {last[$1]=$0; if(!($1 in seen)){seen[$1]=1; ord[++n]=$1}} END{print h; for(i=1;i<=n;i++) print last[ord[i]]}' "$MANIFEST" > "$MANIFEST.tmp" \
    && [ "$(wc -l < "$MANIFEST.tmp")" -ne "$(wc -l < "$MANIFEST")" ] && echo "  （清掉了 $(( $(wc -l < "$MANIFEST") - $(wc -l < "$MANIFEST.tmp") )) 行重复的旧记录）"
  mv -f "$MANIFEST.tmp" "$MANIFEST"
  echo "== status（$PANDA_ROOT）"
  awk -F, 'NR>1{c[$5]++; b+=$3+$4} END{for(k in c) printf "  %-8s %d\n", k, c[k]; printf "  合计 %.1f GB\n", b/1e9}' "$MANIFEST"
  echo "  池 $(($(wc -l < "$PANDA_ROOT/pool.csv") - 1)) 张；磁盘：$(df -h "$PANDA_ROOT" | awk 'NR==2{print $3" 已用 / "$4" 可用 ("$5")"}')"
  echo "  失败的（重跑 all 会自动重试）：$(awk -F, 'NR>1&&$5=="fail"{print $1}' "$MANIFEST" | wc -l) 张 $(awk -F, 'NR>1&&$5=="fail"{printf "%s ", $1}' "$MANIFEST")"
  echo "  manifest 记录 $(($(wc -l < "$MANIFEST") - 1)) 张（应 = 池的张数）"
}

case "${1:-}" in
  init)   cmd_init ;;
  test)   cmd_test ;;
  all)    cmd_all ;;
  status) cmd_status ;;
  *) echo "用法：bash scripts/panda_download.sh {init|test|all|status}（说明见 docs/human-todo-36.md）"; exit 2 ;;
esac
