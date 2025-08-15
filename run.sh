model_dir=/workspace_yuekai/tts/CosyVoice/runtime/triton_trtllm/CosyVoice2-0.5B
model_dir=../CosyVoice2-0.5B
output_dir=./outputs_wenetspeech4tts_l20
# output_dir=./outputs_wenetspeech4tts_h100

torchrun --nproc_per_node=1 --nnodes=1 \
     --rdzv_id=2024 --rdzv_backend="c10d" --rdzv_endpoint="localhost:0" \
    `which flashcosyvoice` \
        --model_path ${model_dir} \
        --huggingface_dataset_split wenetspeech4tts \
        --output_dir ${output_dir} \
        --batch_size_dataloader 256 \
        --batch_size_flow 32 \
        --num_workers 8 \
        --fp16_flow \
        --prefetch 32
