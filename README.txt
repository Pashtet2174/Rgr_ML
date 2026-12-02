ROAD VISION — запуск в Windows

1. Распакуйте архив в отдельную папку. Откройте её в VS Code или терминале PowerShell.
2. Создайте и активируйте виртуальное окружение:
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
3. Установите зависимости:
   python -m pip install PySide6 ultralytics opencv-python
4. Запустите приложение:
   python app.py
5. Нажмите «Загрузить модель» и выберите ваши веса best.pt. Выберите режим и источник.

Для работы на GPU нужна установленная сборка PyTorch с поддержкой CUDA. При отсутствии CUDA используется CPU. Существующее рабочее окружение с GPU можно использовать, установив в нём PySide6.
Порог уверенности задан в начале app.py в CONFIDENCE_THRESHOLD = 0.25.
Камеры выбираются по индексу от 0 до 4. Видеопоток воспроизводится со скоростью обработки, если модель не успевает обрабатывать кадры с исходной частотой. Видео открывается без звука.
Загружайте файлы весов из доверенных источников.
Creating new Ultralytics Settings v0.0.8 file ✅ 
View Ultralytics Settings with 'yolo settings' or at '/root/.config/Ultralytics/settings.json'
Update Settings with 'yolo settings key=value', i.e. 'yolo settings runs_dir=path/to/dir'. For help see https://docs.ultralytics.com/usage/settings
Downloading https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt to 'yolo11s.pt': 100% ━━━━━━━━━━━━ 18.4MB 66.0MB/s 0.3s
New https://pypi.org/project/ultralytics/8.4.225 available 😃 Update with 'pip install -U ultralytics'
Ultralytics 8.4.224 🚀 Python-3.13.16 torch-2.14.1+cu130 CUDA:0 (Tesla T4, 14913MiB)
engine/trainer: agnostic_nms=False, amp=True, angle=1.0, augment=False, auto_augment=randaugment, batch=-1, bgr=0.0, box=7.5, cache=False, cfg=None, channels_last=None, classes=None, close_mosaic=10, cls=0.5, cls_pw=0.0, cls_remap=True, compile=False, conf=None, copy_paste=0.0, copy_paste_mode=flip, cos_lr=False, cutmix=0.0, data=/content/dataset_rtsd8/data.yaml, degrees=0.0, deterministic=True, device=0, dfl=1.5, dgrad=0.5, dis=6.0, distill_model=None, dlam=1.0, dlog=1.0, dnn=False, dropout=0.0, dynamic=False, embed=None, epochs=50, erasing=0.4, exist_ok=False, fliplr=0, flipud=0.0, format=torchscript, fraction=1.0, freeze=None, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, imgsz=640, iou=None, kobj=1.0, line_width=None, lr0=0.01, lrf=0.01, mask_ratio=4, max_det=300, mixup=0.0, mode=train, model=yolo11s.pt, momentum=0.937, mosaic=1.0, multi_scale=0.0, name=rtsd8_yolo11s_colab, nbs=64, nms=None, opset=None, optimize=False, optimizer=auto, overlap_mask=True, patience=15, perspective=0.0, plots=True, pose=12.0, pretrained=True, profile=False, project=/content/drive/MyDrive/yolo_runs, quantize=None, rect=False, resume=False, retina_masks=False, rle=1.0, save=True, save_conf=False, save_crop=False, save_dir=/content/drive/MyDrive/yolo_runs/rtsd8_yolo11s_colab, save_frames=False, save_json=False, save_period=-1, save_txt=False, scale=0.5, seed=0, shear=0.0, show=False, show_boxes=True, show_conf=True, show_labels=True, simplify=True, single_cls=False, source=None, split=val, stream_buffer=False, task=detect, tile=False, tile_overlap=0.2, time=None, tracker=tracktrack.yaml, translate=0.1, val=True, verbose=True, vid_stride=1, visualize=False, warmup_bias_lr=0.1, warmup_epochs=3.0, warmup_momentum=0.8, weight_decay=0.0005, workers=8, workspace=None
Downloading https://ultralytics.com/assets/Arial.Unicode.ttf to '/root/.config/Ultralytics/Arial.Unicode.ttf': 100% ━━━━━━━━━━━━ 22.2MB 305.8MB/s 0.1s
Overriding model.yaml nc=80 with nc=8

                   from  n    params  module                                       arguments                     
  0                  -1  1       928  ultralytics.nn.modules.conv.Conv             [3, 32, 3, 2]                 
  1                  -1  1     18560  ultralytics.nn.modules.conv.Conv             [32, 64, 3, 2]                
  2                  -1  1     26080  ultralytics.nn.modules.block.C3k2            [64, 128, 1, False, 0.25]     
  3                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
  4                  -1  1    103360  ultralytics.nn.modules.block.C3k2            [128, 256, 1, False, 0.25]    
  5                  -1  1    590336  ultralytics.nn.modules.conv.Conv             [256, 256, 3, 2]              
  6                  -1  1    346112  ultralytics.nn.modules.block.C3k2            [256, 256, 1, True]           
  7                  -1  1   1180672  ultralytics.nn.modules.conv.Conv             [256, 512, 3, 2]              
  8                  -1  1   1380352  ultralytics.nn.modules.block.C3k2            [512, 512, 1, True]           
  9                  -1  1    656896  ultralytics.nn.modules.block.SPPF            [512, 512, 5]                 
 10                  -1  1    990976  ultralytics.nn.modules.block.C2PSA           [512, 512, 1]                 
 11                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
 12             [-1, 6]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 13                  -1  1    443776  ultralytics.nn.modules.block.C3k2            [768, 256, 1, False]          
 14                  -1  1         0  torch.nn.modules.upsampling.Upsample         [None, 2, 'nearest']          
 15             [-1, 4]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 16                  -1  1    127680  ultralytics.nn.modules.block.C3k2            [512, 128, 1, False]          
 17                  -1  1    147712  ultralytics.nn.modules.conv.Conv             [128, 128, 3, 2]              
 18            [-1, 13]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 19                  -1  1    345472  ultralytics.nn.modules.block.C3k2            [384, 256, 1, False]          
 20                  -1  1    590336  ultralytics.nn.modules.conv.Conv             [256, 256, 3, 2]              
 21            [-1, 10]  1         0  ultralytics.nn.modules.conv.Concat           [1]                           
 22                  -1  1   1511424  ultralytics.nn.modules.block.C3k2            [768, 512, 1, True]           
 23        [16, 19, 22]  1    822504  ultralytics.nn.modules.head.Detect           [8, 16, None, [128, 256, 512]]
YOLO11s summary: 181 layers, 9,430,888 parameters, 9,430,872 gradients, 21.7 GFLOPs

Transferred 493/499 items from pretrained weights
Freezing layer 'model.23.dfl.conv.weight'
AMP: running Automatic Mixed Precision (AMP) checks...
AMP: checks passed ✅
train: Fast image access ✅ (ping: 0.0±0.0 ms, read: 1019.2±1016.2 MB/s, size: 169.3 KB)
train: Scanning /content/dataset_rtsd8/labels/train... 23261 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 23261/23261 879.6it/s 26.4s
train: New cache created: /content/dataset_rtsd8/labels/train.cache
albumentations: Blur(p=0.01, blur_limit=(3, 7)), MedianBlur(p=0.01, blur_limit=(3, 7)), ToGray(p=0.01, method='weighted_average', num_output_channels=3), CLAHE(p=0.01, clip_limit=(1.0, 4.0), tile_grid_size=(8, 8))
AutoBatch: Computing optimal batch size for imgsz=640 at 60.0% GPU memory utilization.
AutoBatch: CUDA:0 (Tesla T4) 14.56G total, 0.15G reserved, 14.40G available
      Params      GFLOPs GPU_mem (GiB)  forward (ms) backward (ms)                   input                  output
     9430888       21.68         0.395         159.3          1150        (1, 3, 640, 640)                    list
     9430888       43.36         0.684            73         132.5        (2, 3, 640, 640)                    list
     9430888       86.73         1.203          67.1         123.5        (4, 3, 640, 640)                    list
     9430888       173.5         2.134         73.91         127.1        (8, 3, 640, 640)                    list
     9430888       346.9         4.074         609.1         143.7       (16, 3, 640, 640)                    list
AutoBatch: Using batch-size 34 for CUDA:0 8.46G/14.40G (59%) ✅
train: Fast image access ✅ (ping: 0.0±0.0 ms, read: 1349.7±1156.7 MB/s, size: 171.0 KB)
train: Scanning /content/dataset_rtsd8/labels/train.cache... 23261 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 23261/23261 4.9Git/s 0.0s
albumentations: Blur(p=0.01, blur_limit=(3, 7)), MedianBlur(p=0.01, blur_limit=(3, 7)), ToGray(p=0.01, method='weighted_average', num_output_channels=3), CLAHE(p=0.01, clip_limit=(1.0, 4.0), tile_grid_size=(8, 8))
val: Fast image access ✅ (ping: 0.0±0.0 ms, read: 1998.2±830.2 MB/s, size: 112.0 KB)
val: Scanning /content/dataset_rtsd8/labels/val... 2137 images, 0 backgrounds, 0 corrupt: 100% ━━━━━━━━━━━━ 2137/2137 1.9Kit/s 1.1s
val: New cache created: /content/dataset_rtsd8/labels/val.cache
optimizer: 'optimizer=auto' found, ignoring 'lr0=0.01' and determining best 'optimizer' and 'lr0' automatically... 
optimizer: MuSGD(lr=0.01, momentum=0.9) with parameter groups 81 weight(decay=0.0), 88 weight(decay=0.00053125), 87 bias(decay=0.0)
Plotting labels to /content/drive/MyDrive/yolo_runs/rtsd8_yolo11s_colab/labels.jpg... 
Using 23261 train, 2137 val images for fraction=1.0 at imgsz=640
Using 2 dataloader workers
Logging results to /content/drive/MyDrive/yolo_runs/rtsd8_yolo11s_colab
Starting training for 50 epochs...

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
Downloading https://ultralytics.com/assets/Arial.ttf to '/root/.config/Ultralytics/Arial.ttf': 100% ━━━━━━━━━━━━ 755.1KB 79.6MB/s 0.0s
       1/50      8.09G      1.247      1.355     0.8406         11        640: 100% ━━━━━━━━━━━━ 685/685 1.5it/s 7:41
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.4it/s 23.2s
                   all       2137       3108      0.888      0.848      0.921      0.583

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       2/50      8.14G      1.255     0.7368     0.8294          7        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 7:21
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.6it/s 19.9s
                   all       2137       3108       0.91      0.869      0.926      0.616

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       3/50      8.12G      1.282     0.7624     0.8341          7        640: 100% ━━━━━━━━━━━━ 685/685 1.7it/s 6:50
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.5it/s 21.5s
                   all       2137       3108      0.888      0.825      0.885      0.574

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       4/50      8.17G      1.269     0.7539     0.8338         16        640: 100% ━━━━━━━━━━━━ 685/685 1.7it/s 6:43
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.6it/s 20.1s
                   all       2137       3108      0.899      0.872      0.923       0.61

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       5/50      8.12G      1.197       0.68     0.8246         13        640: 100% ━━━━━━━━━━━━ 685/685 1.7it/s 6:48
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.4it/s 22.1s
                   all       2137       3108      0.915      0.879      0.937       0.63

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       6/50      8.17G      1.155      0.643     0.8165          7        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 6:55
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.5it/s 22.0s
                   all       2137       3108      0.941      0.903      0.956      0.657

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       7/50      8.12G      1.121     0.6107     0.8128         15        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 7:04
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.6it/s 20.5s
                   all       2137       3108      0.928      0.917       0.96      0.664

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       8/50      8.17G        1.1     0.5931     0.8097         15        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 7:03
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.6it/s 20.4s
                   all       2137       3108      0.936      0.927      0.965      0.678

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
       9/50      8.12G      1.094     0.5846     0.8082         14        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 7:01
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.5it/s 21.8s
                   all       2137       3108      0.943      0.927       0.97       0.68

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      10/50      8.17G      1.073     0.5687     0.8049          8        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 7:05
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.6it/s 19.9s
                   all       2137       3108      0.925      0.943      0.965      0.687

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      11/50      8.12G      1.062     0.5605     0.8037         12        640: 100% ━━━━━━━━━━━━ 685/685 1.6it/s 7:00
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.5it/s 21.4s
                   all       2137       3108      0.949      0.936      0.969      0.691

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      12/50      8.17G      1.052     0.5502     0.8026          9        640: 100% ━━━━━━━━━━━━ 685/685 1.7it/s 6:54
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95): 100% ━━━━━━━━━━━━ 32/32 1.6it/s 19.5s
                   all       2137       3108      0.944      0.935      0.973      0.704

      Epoch    GPU_mem   box_loss   cls_loss   dfl_loss  Instances       Size
      13/50      8.09G      1.041     0.5406     0.8008         75        640: 75% ━━━━━━━━━─── 516/685 2.2it/s 5:08<1:19
