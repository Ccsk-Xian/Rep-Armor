# Rep-Armor
The repository for public paper Rep-Armor:  Role-Aware Structural Re-parameterization for the tiny lightweight models. The reference deployment environment on PC is shown in requirements.txt

# Data
Reader can construct Mini-ImageNet in /data with image-id and label based on ImageNet. If you wanna Mini-ImageNet directily, please contact us through e-mail at bottom. 

# Training
For training models with Rep-Armor, please reference on the structure of MobileNetV2 on final.py in folder of model.

    python train.py  --model finalNet --arch_name final—40 --trial 66 --dataset miniImage --cuda 0 --seed xx--batch_size xx 
We have published the weight of MobileNetV2 with 0.8M parameters at path/teacher_model, which is the weight demonstrated in paper with accuracy 81.73% on Mini-ImageNet.
# Merging
After training, use eval_onnx.py to merge temporary structures of Rep-Armor into their target operators. It also help you to get models with onnx version.

    python eval_onnx.py  --model finalNet --arch_name MobileNetV2 --trial 66 --dataset miniImage --cuda 0 --weights /root/distill/path/teacher_model/finalNet_miniImage_lr_0.01_decay_0.0005_trial_66/finalNet_best.pth

Modified: We merged the div factors into merge function to reduce lantency and revised TaskOL’s padding and fusion logic to correct output discrepancies at feature-map boundaries.
# Transforming
Utilizing tt.py to transform models into tf-lite version with 8-bit quantization. Notably, if you wanna use validation function on STM32CubeXM or STM32CubeIDE to verify the operation of models on specific MUC, the type of output should be tf.float32. More information please reference on [here](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/image_classification/deployment/README_STM32H7.md). Notably, we have provided critical file for X-CUBE-AI and TinyEngine for deploying tiny models, respectively. (in each folder)

Modified:Redundant transposes between NHWC and NCHW increase the activation memory required for deployment on the STM32H7A3. To eliminate these transposes, we use rewrite_layout.py to rewrite the quantized model so that the intervening operations remain in NHWC. Under identical code-generation settings, this rewrite eliminates all 55 transpose operators in the deployed graph and reduces the activation buffer about 38% reduction).
    
    python rewrite_layout.py final_best.tflite final_best_nhwc.tflite



# Deployment
We recommend deploying models on MCUs with [X-CUBE-AI](https://www.st.com/en/embedded-software/x-cube-ai.html) and [TinyEngine](https://github.com/mit-han-lab/tinyengine) . X-CUBE-AI is STMicroelectronics’ official AI library for the STM32 family, while TinyEngine—developed by Professor Song Han’s team—is a TinyML inference engine whose patch-based execution and depth-wise-convolution optimizations help avoid peak-memory overflow. Below, we provide example workflows for both libraries.
Modified: We have added a new MCU deployment on ESP32-S3 as shown in the file Esp32.

# Test on board 
Download and flash Keil (.hex files) on STEM32H7A3

Utilizing export_board_dataset.py to process test dataset and save files in tour output path:

    python export_board_dataset.py --dataset miniImage --split val \
  --model final_best_nhwc.tflite --limit 0 --output mini_test_uart
  
You can use 

    python -m serial.tools.list_ports -v
    
to identify the COM number of your board, like COM3, and use
    
    python "your path\upload_board_dataset.py" --port COM3 --data "your path\mini_test_uart" --output "your path\board_test_all"

to get the test results. The log including Top-1 accuracy will be exhibited per 10 pictures. 

If you have any questions, please contact us at ccsk1wsl@stu.xupt.edu.cn.

