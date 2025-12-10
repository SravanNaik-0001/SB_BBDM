# srun --gres=gpu:10 --pty bash #requesting 10 nodes of gpu
# module load anaconda3/2024.02-1
# conda activate ConditionalBBDM
# cd sayali/ConditionalBBDM-for-VHR-SAR-to-Optical1/
# nvidia-smi
# cd ~/sayali/ConditionalBBDM-for-VHR-SAR-to-Optical1/results/MSAW-512/LBBDM-f4/log
# ls -t events.out.tfevents.* | tail -n +4 | xargs rm -f

# srun -p cse-gpu-all --nodelist=dgx-a100-02 --pty bash

#1 python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids  4,5,6,7,8,9,11

#2python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --sample_to_eval --gpu_ids 2,4,7,8

# python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids 1,2,3,4,5,6,7,8,9,10 --resume_model results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_44.pth

# best model output/ python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --sample_to_eval --gpu_ids 0,1,2,3,4,5 --resume_model results/MSAW-512/LBBDM-f4/checkpoint/top_model_epoch_27.pth
# t1python3 preprocess_and_evaluation.py -f rename_samples -r ./results/MSAW-512/LBBDM-f4/sample_to_eval -s 200 -t renamed_200

# t2python3 preprocess_and_evaluation.py -f rename_samples -r ./results/MSAW-512/LBBDM-f4/sample_to_eval -s ground_truth -t renamed_ground_truth

#lpis python3 preprocess_and_evaluation.py   -f LPIPS   -s ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200  -t ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_ground_truth   -n 1   > lpips_log_vqf4_bestNew43_.txt 2>&1

# python3 evaluation/metrics.py 

# export CUDA_VISIBLE_DEVICES=6
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True