如何使用Yolov8训练使用 光伏巡检太阳能电池板航拍红外缺陷数据集 2186张，nc:3 3类 “旁路二极管“, “电池单元故障“, “热点，实现可视化及评估
@[toc]
以下文字及代码仅供参考。

yolo光伏板热斑缺陷检测数据集2186张，nc:3
目标检测光伏巡检太阳能电池板航拍红外缺陷数据集、![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/02ff32ee9c9f44e78ec214a62bb576d4.png)


names: ['Bypass Diode', 'Cell Fault', 'Hotspot']
名称：["旁路二极管", "电池单元故障", "热点"]
共2186张，8:1:1比例划分![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e0f9a512f5bc4bdca403ac475eebb5d6.png)


train：1748张，val：218张，test：220张
标注文件为YOLO适用的txt格式。可以直接用于yolo模型训练

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/83f5797672e84e5b92d1c41ec3e2f43c.png)

包括数据集转换、训练、评估和推理部分。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b7fd891da8c9465fa11f341a6eaf21e8.png)

### 完整项目代码

```python
import os
import sys
import xml.etree.ElementTree as ET
from PIL import Image
import torch
from ultralytics import YOLO
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QLabel, QPushButton
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
import cv2
import numpy as np

# 数据集转换函数
def convert(size, box):
    dw = 1./size[0]
    dh = 1./size[1]
    x = (box[0] + box[1])/2.0
    y = (box[2] + box[3])/2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x*dw
    w = w*dw
    y = y*dh
    h = h*dh
    return (x,y,w,h)

def convert_annotation(dataset_path, output_path, image_id, classes):
    in_file = open(os.path.join(dataset_path, 'Annotations', f'{image_id}.xml'))
    out_file = open(os.path.join(output_path, f'{image_id}.txt'), 'w')
    tree=ET.parse(in_file)
    root = tree.getroot()
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    for obj in root.iter('object'):
        difficult = obj.find('difficult').text
        cls = obj.find('name').text
        if cls not in classes or int(difficult) == 1:
            continue
        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text), float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
        bb = convert((w,h), b)
        out_file.write(str(cls_id) + " " + " ".join([str(a) for a in bb]) + '\n')

# 转换数据集格式
def convert_datasets():
    dataset_paths = [
        ('solar_panel_defects', 'datasets/solar_panel_defects')
    ]

    classes_solar_panel_defects = ["旁路二极管", "电池单元故障", "热点"]

    for dataset_name, dataset_path in dataset_paths:
        print(f"Converting {dataset_name} dataset...")
        output_path = os.path.join(dataset_path, 'labels')
        if not os.path.exists(output_path):
            os.makedirs(output_path)

        sets=[('train','train'),('val','val')]
        for image_set,image_type in sets:
            list_file = open('%s/%s_%s.txt'%(dataset_path, dataset_name, image_set), 'w')
            image_ids = open('%s/ImageSets/Main/%s.txt'%(dataset_path, image_set)).read().strip().split()
            for image_id in image_ids:
                list_file.write('%s/images/%s/%s.jpg\n'%(dataset_path, image_set, image_id))
                convert_annotation(dataset_path, output_path, image_id, classes_solar_panel_defects)
            list_file.close()

# 训练脚本
def train_model():
    # 设置随机种子以保证可重复性
    torch.manual_seed(42)

    # 定义数据集路径
    dataset_config = 'data.yaml'

    # 加载预训练的YOLOv8n模型
    model = YOLO('yolov8n.pt')

    # 训练模型
    results = model.train(
        data=dataset_config,
        epochs=100,
        imgsz=640,
        batch=16,
        name='solar_panel_defects',
        project='runs/train'
    )

    # 评估模型
    metrics = model.val()

    # 保存最佳模型权重
    best_model_weights = 'runs/train/solar_panel_defects/weights/best.pt'
    print(f"Best model weights saved to {best_model_weights}")

# 评估脚本
def evaluate_model():
    # 初始化YOLOv8模型
    model = YOLO('runs/train/solar_panel_defects/weights/best.pt')

    # 评估模型
    metrics = model.val()

    # 打印评估结果
    print(metrics)

# 推理脚本
class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setWindowTitle("Solar Panel Defect Detection")
        self.setGeometry(100, 100, 800, 600)
        
        # 初始化YOLOv8模型
        self.model = YOLO('runs/train/solar_panel_defects/weights/best.pt')
        
        # 设置类别名称
        self.class_names = ['旁路二极管', '电池单元故障', '热点']
        
        # 创建界面元素
        self.label_display = QLabel(self)
        self.label_display.setGeometry(10, 10, 780, 400)
        
        self.button_select_image = QPushButton("Select Image", self)
        self.button_select_image.setGeometry(10, 420, 150, 30)
        self.button_select_image.clicked.connect(self.select_image)
        
        self.button_select_video = QPushButton("Select Video", self)
        self.button_select_video.setGeometry(170, 420, 150, 30)
        self.button_select_video.clicked.connect(self.select_video)
        
        self.button_start_camera = QPushButton("Start Camera", self)
        self.button_start_camera.setGeometry(330, 420, 150, 30)
        self.button_start_camera.clicked.connect(self.start_camera)
        
        self.button_stop_camera = QPushButton("Stop Camera", self)
        self.button_stop_camera.setGeometry(490, 420, 150, 30)
        self.button_stop_camera.clicked.connect(self.stop_camera)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        self.cap = None
        self.results = []

    def select_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png);;All Files (*)", options=options)
        if file_path:
            self.process_image(file_path)

    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append((image_path, annotated_frame))

    def select_video(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_path:
            self.process_video(file_path)

    def process_video(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            results = self.model(frame)
            annotated_frame = self.draw_annotations(frame, results)
            self.display_image(annotated_frame)
            self.results.append((video_path, annotated_frame))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.cap.release()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def stop_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.label_display.clear()

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append(('camera', annotated_frame))

    def draw_annotations(self, frame, results):
        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                r = box.xyxy[0].astype(int)
                cls = int(box.cls[0])
                conf = box.conf[0]
                
                label = f"{self.class_names[cls]} {conf:.2f}"
                color = (0, 255, 0)
                cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, 2)
                cv2.putText(frame, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return frame

    def display_image(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.label_display.setPixmap(pixmap.scaled(self.label_display.width(), self.label_display.height()))

if __name__ == "__main__":
    # 运行模式选项
    mode = input("Enter mode (convert, train, evaluate, infer): ")

    if mode == "convert":
        convert_datasets()
    
    elif mode == "train":
        train_model()
    
    elif mode == "evaluate":
        evaluate_model()
    
    elif mode == "infer":
        app = QApplication(sys.argv)
        window = MainWindow()
        window.show()
        sys.exit(app.exec_())
    
    else:
        print("Invalid mode. Please choose from 'convert', 'train', 'evaluate', 'infer'.")
```

### 数据集配置文件 (`data.yaml`)

创建一个 `data.yaml` 文件来配置数据集路径和类别信息。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fad239bca7b542799f27c19baaf9d212.png)



### 文件结构

```
solar_panel_defect_detection/
├── main.py
├── datasets/
│   └── solar_panel_defects/
│       ├── labels/
│       │   ├── train/
│       │   └── val/
│       ├── images/
│       │   ├── train/
│       │   └── val/
│       ├── train.txt
│       └── val.txt
├── data.yaml
└── requirements.txt
```

### 安装依赖项

首先，确保你已经安装了所有必要的依赖项。你可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：
```
opencv-python
torch==1.9
ultralytics
PyQt5
```

### 运行步骤总结

1. **克隆项目仓库**（如果有的话）：
   ```bash
   git clone https://github.com/yourusername/solar_panel_defect_detection.git
   cd solar_panel_defect_detection
   ```

2. **安装依赖项**：
   ```bash
   pip install -r requirements.txt
   ```

3. **转换数据集格式**（如果需要）：
   ```bash
   python main.py convert
   ```

4. **训练模型**：
   ```bash
   python main.py train
   ```

5. **评估模型**：
   ```bash
   python main.py evaluate
   ```

6. **运行推理界面**：
   ```bash
   python main.py infer
   ```

7. **操作界面**：
   - 选择图片进行检测。
   - 选择视频进行检测。
   - 使用摄像头进行实时检测。



### 总结

以上是完整的基于YOLOv8的光伏板热斑缺陷检测系统的项目介绍和代码实现。该项目支持图片检测、视频检测和调用摄像头进行实时检测，并提供了详细的注释和使用说明。希望这些详细的信息和代码能够帮助你顺利实施和优化你的光伏板热斑缺陷检测系统
