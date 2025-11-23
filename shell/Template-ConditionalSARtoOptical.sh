#train
# srun --gres=gpu:9 --pty bash

python main1.py --config configs/Template-ConditionalSARtoOptical.yaml --train --sample_at_start --save_top --sample_to_eval --gpu_ids 0,2,3,5,6,13,15

# python3 main.py --config configs/Template_LBBDM_f4.yaml --train --sample_at_start --save_top --gpu_ids 0 \
# --resume_model path/to/model_ckpt --resume_optim path/to/optim_ckpt

#test
# python main.py --config configs/Template-ConditionalSARtoOptical.yaml --sample_to_eval --gpu_ids 0,1,2,3,4,5,6

# python3 main.py --config configs/Template_LBBDM_f4.yaml --sample_to_eval --gpu_ids 0 \
# --resume_model path/to/model_ckpt --resume_optim path/to/optim_ckpt

#preprocess and evaluation
## rename
#python3 preprocess_and_evaluation.py -f rename_samples -r root/dir -s source/dir -t target/dir
-r ./results/MSAW-512/LBBDM-f4/sample_to_eval -s 200 -t renamed_200
python3 preprocess_and_evaluation.py -f rename_samples -r ./results/MSAW-512/LBBDM-f4/sample_to_eval -s condition -t renamed_condition
## copy
#python3 preprocess_and_evaluation.py -f copy_samples -r root/dir -s source/dir -t target/dir

## LPIPS
#python3 preprocess_and_evaluation.py -f LPIPS -s source/dir -t target/dir -n 1
python3 preprocess_and_evaluation.py   -f LPIPS   -s ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_condition   -t ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_groundtruth   -n 1   > lpips_condition_log.txt 2>&1

python3 preprocess_and_evaluation.py   -f LPIPS   -s ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200   -t ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_groundtruth   -n 1   > lpips_log.txt 2>&1
## max_min_LPIPS
#python3 preprocess_and_evaluation.py -f max_min_LPIPS -s source/dir -t target/dir -n 1
python3 preprocess_and_evaluation.py   -f max_min_LPIPS   -s ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200   -t ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_groundtruth   -n 1   > max_min_lpips_log.txt 2>&1
## diversity
#python3 preprocess_and_evaluation.py -f diversity -s source/dir -n 1
python3 preprocess_and_evaluation.py -f diversity -s ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200_ep1 -n 1

## fidelity
#fidelity --gpu 0 --fid --input1 path1 --input2 path2
fidelity --gpu 0 --fid   --input1 ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_200_ep1   --input2 ./results/MSAW-512/LBBDM-f4/sample_to_eval/renamed_ground_truth_ep1   > fid_log.txt 2>&1