# ROS2 Remote Car Control (Joystick)

This folder contains only the joystick-based driving part extracted from the ROS workspace.

## System boundary 

- The vehicle lower controller is an STM32 MCU running a closed-source FreeRTOS firmware.
- That lower-layer firmware is not open source and is outside the scope of this repository.
- All modifications in this project are on the upper computer side only:
  - originally Raspberry Pi
  - later Jetson Nano
- The ROS2 code here belongs to the upper computer stack (joystick input, topic bridging, and `cmd_vel` publishing).

## Included files

- `nodes/joystick_control.py`
  - Subscribes to `ros_robot_controller/joy`
  - Converts joystick input to `geometry_msgs/Twist`
  - Publishes driving command to `controller/cmd_vel`
- `launch/joystick_control.launch.py`
  - Runs the joystick control node with speed limits and optional cmd_vel remap
- `launch/joy_control.launch.py`
  - Namespaced launcher for multi-robot usage

## Required runtime dependencies

- ROS2 Python (`rclpy`)
- `sensor_msgs`, `geometry_msgs`, `std_srvs`
- `ros_robot_controller_msgs`
- `sdk.common` (for `val_map`)
- A joy source publishing `ros_robot_controller/joy`

## Typical use

```bash
ros2 launch peripherals joystick_control.launch.py max_linear:=0.5 max_angular:=2.0
```

or with namespace:

```bash
ros2 launch multi joy_control.launch.py namespace:=robot_master remap_cmd_vel:=/controller/cmd_vel
```
