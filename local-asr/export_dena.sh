#!/usr/bin/env bash
# DeNA 日本語対話版 (.nemo) を sherpa-onnx INT8 へ変換するスクリプト。
#
# 想定環境: Linux または WSL2 Ubuntu（自宅デスクトップを推奨）。
# VAIO 上で変換する必要はない。生成されたモデルフォルダを VAIO へコピーするだけ。
#
# 公式 export スクリプトは model_name が NVIDIA ベース版に固定されているため、
# ここで DeNA 版へ書き換えてから実行する（アーキテクチャ不変のため他は不要）。
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p models-src
cd models-src

if [ ! -d sherpa-onnx ]; then
  git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/k2-fsa/sherpa-onnx.git
  cd sherpa-onnx
  git sparse-checkout set scripts/nemo/nemotron-3.5-asr-streaming-0.6b
  cd ..
fi

python3 -m venv .export-venv
# shellcheck disable=SC1091
source .export-venv/bin/activate
pip install -U pip
pip install Cython packaging
pip install "nemo_toolkit[asr] @ git+https://github.com/NVIDIA/NeMo.git@main"
pip install onnxruntime ipython sentencepiece kaldi-native-fbank soundfile librosa
pip install huggingface_hub

SCRIPT=sherpa-onnx/scripts/nemo/nemotron-3.5-asr-streaming-0.6b/export_onnx.py
# ベース版固定の model_name を DeNA 版へ差し替える（1箇所のみ）。
sed -i 's#nvidia/nemotron-3.5-asr-streaming-0.6b#dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue#' "$SCRIPT"

# 80/160/320/560/1120ms すべて書き出す（数分〜）。
for MS in 80 160 320 560 1120; do
  python3 "$SCRIPT" --chunk-size-ms "$MS"
done

echo "変換完了: models-src/ 配下の sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-*-int8 を VAIO へコピー"
