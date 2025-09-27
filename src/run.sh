#!/usr/bin/env bash
# Set bash to 'debug' mode, it will exit on :
# -e 'error', -u 'undefined variable', -o ... 'error in pipeline', -x 'print commands',
set -e
set -u
set -o pipefail

train_set="train_960"
valid_set="dev"
test_sets="dev_clean dev_other test_clean test_other"

asr_config=conf/tuning/train_asr_Q_transformer3_HierDecayv2.yaml
lm_config=conf/tuning/train_lm_transformer2.yaml
inference_config=conf/decode_asr.yaml

asr_tag=IML-Spikeformer

use_lm=false
skip_data_prep=false
skip_train=false

./asr.sh \
    --skip_data_prep ${skip_data_prep}\
    --skip_train ${skip_train}\
    --stage 1 \
    --lang en \
    --ngpu 8 \
    --use_lm ${use_lm} \
    --nbpe 5000 \
    --max_wav_duration 30 \
    --asr_tag "${asr_tag}" \
    --gpu_inference false \
    --speed_perturb_factors "0.9 1.0 1.1" \
    --asr_config "${asr_config}" \
    --lm_config "${lm_config}" \
    --inference_config "${inference_config}" \
    --train_set "${train_set}" \
    --valid_set "${valid_set}" \
    --test_sets "${test_sets}" \
    --lm_train_text "data/${train_set}/text data/local/other_text/text" \
    --bpe_train_text "data/${train_set}/text" "$@"
