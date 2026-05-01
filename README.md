# Road Damage Detection

Minimal project to keep the working pipeline in one place.

## What is included

- `scripts/`: small runners for train/export/deploy
- `code/finalproject_yolov7_utils/`: core Python utilities from finalproject
- `code/road_demo_notebooks_py/`: notebook code exported to `.py`
- `car_remote_control_ros2/`: joystick driving code (ROS2) + launch files

## Quick run

Train + ONNX export (finalproject):

```bash
bash scripts/finalproject_train_export.sh
```

Deploy on Jetson Nano (ONNX -> TensorRT -> inference):

```bash
bash scripts/finalproject_deploy_nano.sh /path/to/e6792-2026spring-finalproject-alim
```

Road demo export (`best.pt` -> ONNX -> TensorRT engine):

```bash
bash scripts/road_demo_export_trt.sh /root/road_demo/11m /root/road_demo/best_yolo11m.engine
```

## Notes

- Bash scripts are intended for Linux/Jetson.
- `trtexec` is required on the deployment machine.
- Large datasets, model weights, and engine binaries are intentionally not stored here.
