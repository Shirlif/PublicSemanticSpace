# PSS × Genie Sim G2 传感器清单

> 日期：2026-11-29
> 状态：**静态盘点**（源码 + 配置 + HAL 消息定义），未跑仿真。标 `⚠️` / `❓` 的项必须在 Isaac Sim 6.2 里实测确认。
> 原则：**只记录 AgiBot 有什么，不判断它是否满足 PSS 的契约。** 适配是下一步。
> 来源：`AgibotTech/genie_sim@4b0790e`（VERSION 3.6.0，2026-11-24）、`AgibotTech/genie_sim_robot_model@fb6de33`（子模块钉在同一 SHA，2026-11-13）
> 本地缓存：`_external/agibot/_inventory/`（`.gitignore` 已忽略 `_external/`）
> 备注：README 声称 sim-real 差异 <10%（arXiv 2611.15020），本清单不采信、不引用为证据。

---

## 0. 一句话

**G2 全线在仿真里实际能拿到的，是“5 路相机 + 接触 + 关节/力矩 + 位姿 + 夹爪力/温度”；LiDAR 和 IMU 有代码路径但默认场景未启用；触觉、音频、足底压力在 G2 仿真里没有。**

---

## 1. G2 变体与关节组

| 项 | 内容 |
|---|---|
| 机身 | `body:=g2`，5-DoF 躯干 + 3-DoF 头 |
| 手臂 | `crs` 或 `crsB`（ROKAE），每侧 7-DoF |
| 末端 | `omnipicker`、`swiftpicker`、`wuji`、`no_gripper` |
| 底盘 | 四轮转向（Four-wheel-steering） |
| 已发布配置 | `G2_crs_omnipicker`、`G2_crsB_omnipicker`、`G2_crsB_wuji`、`G2_crsB_90D`、`G2_crs_90D`、`G2_omnipicker_fixed` |
| 关节命名 | `idx21_arm_l_joint1` … `idx67_arm_r_joint7`；`idx11_head_joint1..3`；`idx01_body_joint1..5` |

来源：`genie_sim_robot_model/robots/genie/g2/robot.yml`、`genie_sim/source/data_collection/config/robot_cfg/G2_*.json`

---

## 2. 相机清单

### 2.1 默认场景（`scene_flat_g2_op.yaml` / `scene_wbc_g2_wuji.yaml`）

| 相机 | prim_path | 模态 | 分辨率 | 频率 | 状态 |
|---|---|---|---:|---:|---|
| Head Front | `/G2/head_link3/Head_Front_Camera` | RGB + depth | 640×400 | 10 Hz | ✅ |
| 其他 | — | — | — | — | `lidars: []`，无腕部相机 |

### 2.2 数据采集配置（`G2_crsB_omnipicker.json`）

| 相机 | prim_path | 分辨率 | 状态 |
|---|---|---|---:|
| Head Front | `/G2/head_link3/Head_Front_Camera` | 640×400 | ✅ |
| Head Left | `/G2/head_link3/head_left_Camera` | 1920×1536 | ✅ |
| Head Right | `/G2/head_link3/head_right_Camera` | 1920×1536 | ✅ |
| Left Wrist | `/G2/gripper_l_camera_link/Left_Camera` | 1280×1056 | ✅ |
| Right Wrist | `/G2/gripper_r_camera_link/Right_Camera` | 1280×1056 | ✅ |

### 2.3 LLM 任务相机配置（`benchmark/config/llm_task/wuji_ipc/cameras.yaml`）

| 相机 | frame_id | 分辨率 | 频率 | 模型 | 内参 |
|---|---|---:|---:|---|---|
| Head Front | `head_link3` | 640×400 | 10 Hz | `opencvPinhole` | fx 306.691, fy 306.551, cx 319.901, cy 201.291 |
| Left Wrist | `hand_l_base_link` | 960×768 | 10 Hz | `opencvFisheye` | fx 363.118, fy 363.168, cx 482.899, cy 372.766 |
| Right Wrist | `hand_r_base_link` | 960×768 | 10 Hz | `opencvFisheye` | 同上 |

- 每条相机条目带 `extrinsic.xyz` + `extrinsic.wxyz`（相机相对父 link）。
- 任务录制 `recording_setting.fps = 30`，`num_of_episode = 6`。
- 相机分组：`camera_mode` 有 `off / cam3 / cam4 / cam6 / full` 五档；`cam3` 为默认。`camera_group` 控制单条目是否进入某一档，`depth_group` 可让 depth 单独在高档才开。

### 2.4 相机可发布的派生流

| 流 | 说明 | 状态 |
|---|---|---|
| `rgb` | 原始彩色 | ✅ |
| `noised_rgb` | 5 种噪声：`gaussian`、`poisson`、`salt_pepper`、`speckle`、`quantization`；另有 `brownian` kernel 但不在默认选择列表 | ✅ |
| `depth` | `distance_to_image_plane` | ✅ |
| `camera_info` | 内参 + 畸变模型/系数 | ✅ |
| `pointcloud_from_depth` | 深度反投影点云 | ✅ |
| `bbox2_loose` / `bbox2_tight` | 2D 检测框 | ✅（是否默认挂载 ❓） |
| `bbox3` | 3D 框 | ✅（是否默认挂载 ❓） |
| `semantic` | 语义分割 | ✅（是否默认挂载 ❓） |

相机名称映射（数据转换器）：`head_front_rgbd`、`head_left_stereo`、`head_right_stereo`、`hand_left_rgbd`、`hand_right_rgbd`；变体里还出现 `head_center_fisheye`（⚠️ 是否属于 G2 需核实）。

---

## 3. 非相机传感器清单

| 传感器 | 原生入口 | 字段 | 单位/说明 | 状态 |
|---|---|---|---|---|
| **接触** | `/contact_states`（`gazebo_msgs/ContactsState`） | 接触对、接触点、法向/摩擦/合力 | `contact_publish.scope` 默认 `robot_scene`；可切 `all` / `robot_only`；`include_self_contacts` 默认 false | ✅ |
| **关节** | `/joint_states`、`/joint_states_scene` | `name`、`position`、`velocity`、`effort` | rad / rad·s⁻¹ / N·m | ✅ |
| **关节力矩** | `TorqSensorState` | `act_torque[]`、`torque[]`、`real_torque[]` | float64 数组 | ✅ |
| **位姿** | `PoseStates` | `names[]`、`PoseState[]`、`TorqSensorState[]` | `x,y,z,rx,ry,rz` | ✅ |
| **IMU** | `IMUSensor` → `/imu` | 角速度、线加速度、姿态 | Isaac 6.2 `isaacsim.sensors.experimental.physics.IMUSensor` | ⚠️ 代码路径存在；默认 G2 场景未配置，URDF 无 imu link |
| **LiDAR** | `RtxLidar` → 点云 + `LaserScan` | `x,y,z`（m）、`reflectivity`（0–255）、`tag`、`line`、`offset_time` | livox 风格；schema 默认 `num_cols=400, num_rows=96, min_elev=-7°, max_elev=52°` | ⚠️ schema 支持；默认 G2 场景 `lidars: []`；装配器要求机器人 USD 里有 `OmniLidar` prim |
| **夹爪力** | `ClawHand` | `position`、`velocity`、`force` | uint32；`gripper.max_force = 10` | ✅（HAL） |
| **夹爪温度** | `AgiClawHandState` | `state`、`pos`、`temperature`、`finger_pos` | uint32 | ✅（HAL） |
| **灵巧手** | `InspireHand` | 拇指 2 关节 + 食指/中指/无名指/小指 + 腕 x/y | int32 | ✅（HAL） |
| **足底压力** | `FootSensorState` → `SensorState.int16[] presure` | 压力数组 | — | ⚠️ G2 是四轮底盘，预计不适用；更可能用于 G1/H1 双足 |
| **六维力** | `wrench.proto` | `force`（N）、`torque`（N·m） | 类型存在 | ⚠️ 未找到 Genie Sim 里的发布路径，需核实 |
| **里程计** | `/odom`、`odometry.proto` | 位姿/速度 | — | ✅ |
| **电池** | `battery_state.proto` | 电量/电压/电流等 | 遥测 | ✅ |
| **RealSense 相机** | `rs2_camera.proto` | color + depth + 内参 + 畸变模型 | `ImageType_COLOR/DEPTH`；畸变模型含 `MODIFIED_BROWN_CONRADY`、`INVERSE_BROWN_CONRADY`、`FTHETA`、`BROWN_CONRADY`、`KANNALA_BRANDT4` | ✅（HAL） |
| **语义/框** | 相机派生 | 语义分割、2D 框、3D 框 | — | ✅ |
| **触觉** | — | — | — | ❌ G2 仿真里没有；AgiBot World **真实数据集**有 visual tactile，但不是仿真 |
| **音频** | — | — | — | ❌ 未找到麦克风/音频发布路径 |
| **热成像** | — | — | — | ❌ 只有夹爪 `temperature`，不是热像仪 |

---

## 4. 仿真后端支持矩阵

| 传感器 | Isaac Sim 后端 | Newton standalone | MuJoCo 后端 |
|---|---|---|---|
| Camera RGB / Depth | ✅ | ✅ | ✅ |
| Semantic / BBox | ✅ | ❓ | ❓ |
| LiDAR | ✅（RTX） | ❌ 文档明确未接线，`lidars: []` 为保留 schema | ❓ |
| IMU | ⚠️ 代码路径 | ❌ 文档明确未接线 | ❓ |
| Contact | ✅ | ✅（`/contact_states`） | ✅ |
| Tactile | ❌ | ❌ | ❌ |
| Force/Torque | ⚠️ 关节力矩 | ❓ | ❓ |
| GPS | ❌ | ❌ | ❌ |

依据：`genie_sim_engine_newton/docs/ovrtx_sync.md` 明确写：“Sensor types other than camera RGB / depth: lidar, IMU, tactile, force/torque, and GPS are not wired into newton-standalone”。

**结论：要传感器种类最全，必须走 Isaac Sim 后端，不要用 Newton standalone 做感官采集。**

---

## 5. HAL 原生消息字段（AIMDK）

> 这是 AgiBot 自己的数据格式，不是 ROS 标准；适配器按这些字段做映射。

### 5.1 相机

```text
CameraInfo { width, height, ppx, ppy, fx, fy, model, coeffs[] }
GetCameraDataResponse { serial_no, color_info, color_image, depth_info, depth_image }
ImageType { DEPTH=1, COLOR=2 }
DistortionType { MODIFIED_BROWN_CONRADY, INVERSE_BROWN_CONRADY, FTHETA, BROWN_CONRADY, KANNALA_BRANDT4 }
```

### 5.2 关节 / 力矩 / 位姿

```text
JointState { name, sequence, position, velocity, effort }
JointCommand { name, sequence, position, velocity, effort, stiffness, damping }
TorqSensorState { act_torque[], torque[], real_torque[] }
PoseState { x, y, z, rx, ry, rz }
PoseStates { names[], poses[], torqs[] }
Wrench { force: Vec3(N), torque: Vec3(N·m) }
```

### 5.3 LiDAR

```text
LivoxPoint { offset_time, x, y, z, reflectivity, tag, line }
LivoxPointCloud { header, timebase, point_num, lidar_id, rsvd[3], points[] }
```

### 5.4 手 / 夹爪 / 足底

```text
HandState { left: SingleHandState, right: SingleHandState }
InspireHand { Finger{thumb_pos_0, thumb_pos_1, index_pos, middle_pos, ring_pos, pinky_pos}, Wrist{x, y} }
ClawHand { position, velocity, force }
AgiClawHandState { state, pos, temperature, finger_pos }
FootSensorState { header, names[], states: SensorState[] }
SensorState { int16[] presure }
```

---

## 6. 明确没有 / 不能声称

1. **G2 仿真没有触觉阵列。** Wuji 手 xacro 无 tactile/pressure 字段；Genie Sim 的传感器工厂只有 Camera / Lidar / IMU / Contact，没有 tactile。AgiBot World 的 “visual tactile” 是真实数据，不能当仿真传感器用。
2. **G2 仿真没有音频。** 没有 microphone publisher，也没有 audio sensor 类。
3. **G2 仿真没有足底压力。** 四轮底盘无足；`FootSensorState` 是 HAL 通用消息，预计用于双足机型。
4. **LiDAR / IMU 默认不开。** 代码路径存在，但 G2 默认场景 `lidars: []`、无 `imu:` 块；URDF 也没有 imu/lidar link。要开必须自己写 scene YAML + 确认 USD 里有 `OmniLidar` / IMU prim。
5. **Newton standalone 不是全传感器后端。** 只有 camera RGB/depth 真正接线；其他都是保留 schema。

---

## 7. 待实测清单（跑起 Isaac 6.2 后逐项确认）

| # | 问题 | 怎么确认 |
|---|---|---|
| 1 | G2 `robot_fix.usda` 里是否有 `OmniLidar`、IMU prim？prim_path 是什么？ | 打开 USD 或 `ros2 topic list` + `tf` 查 |
| 2 | `contact_publish` 默认是否真的发布 `/contact_states`？scope 是 `robot_scene` 吗？ | `ros2 topic echo /contact_states` |
| 3 | `semantic` / `bbox2` / `bbox3` 是否被挂到 G2 任务？ | 查运行时 `config["sensors"][*]["publish"]` |
| 4 | 数据采集实际录几路相机？3 路（head + 2 wrist）还是 5 路？ | 查 `camera_list` 与输出目录 |
| 5 | `head_center_fisheye` 属于哪个 G2 变体？ | 查变体配置 / USD |
| 6 | IMU 是通过 scene `imu:` 块还是机器人 USD 配置？ | 查 Newton/Isaac assembler + 场景 YAML |
| 7 | `wrench.proto` 在 G2 上是否有发布路径？ | `ros2 topic list` + 代码调用链 |
| 8 | 夹爪 `force` / `temperature` 是否在仿真里真实更新，还是常量？ | 跑一条抓取 episode 看数值变化 |

---

## 8. 对 PSS 适配的含义（先记录，不动手）

**不拿 PSS 的契约去筛他们的数据。** 适配器只做三件事：单位、坐标系、字段搬运。

| 他们的原生字段 | 可能的 PSS 落点 | 备注 |
|---|---|---|
| `CameraInfo` + `color_image` + `DepthImage` | 现有 detector / encoder 路径 | 保留原始分辨率与畸变模型，不强行 resize |
| `semantic` / `bbox2` / `bbox3` | 评测用 GT / 检测 | 只在需要时消费 |
| `/joint_states` | runtime `robot_q` | 补 `qd`、`effort` |
| `TorqSensorState` | 新增 proprio 字段 | 现在 bundle 只有 `q/qd/tau` |
| `/contact_states` | bundle `contact_points` / `net_force_n` | 已有字段，可直接接 |
| `ClawHand.force` / `AgiClawHandState.temperature` | 夹爪状态 | 新增 |
| LiDAR `LivoxPointCloud` | 几何/关系层 | 需要新增点云适配器 |
| IMU | 新增 proprio 字段 | 需要新增 |
| 触觉 | — | **他们没有，就不要求；标 `unavailable`** |
| 音频 | — | **他们没有，就不要求；标 `unavailable`** |

---

## 9. 复现与原始文件

- 仓库：`https://github.com/AgibotTech/genie_sim`（`4b0790e`，VERSION 3.6.0）
- 机器人模型：`https://github.com/AgibotTech/genie_sim_robot_model`（`fb6de33`，子模块同 SHA）
- 本地缓存：`_external/agibot/_inventory/`
  - `genie_sim_tree.json`、`robot_model_tree.json`：完整文件树
  - `protocol/`：AIMDK HAL 消息定义
  - `src/`：相机/LiDAR/IMU 发布器、数据转换器
  - `cfg/`：G2 机器人配置、场景 YAML、相机 YAML
  - `docs/`：README、scene schema、后端文档
  - `robot/`：G2 xacro/URDF、robot.yml、README

关键源码位置：

| 内容 | 路径（upstream） |
|---|---|
| 相机发布 | `source/data_collection/server/ros_publisher/camera.py` |
| 相机噪声 | `source/data_collection/server/ros_publisher/camera_noiser.py` |
| 相机内参 | `source/data_collection/server/ros_publisher/camera_info.py` |
| LiDAR 发布 | `source/data_collection/server/ros_publisher/lidar.py` |
| IMU 发布 | `source/data_collection/server/ros_publisher/imu.py` |
| 传感器编排 | `source/data_collection/server/ros_publisher/base.py` |
| 场景 schema | `source/geniesim_ros/src/ros_ws/src/genie_sim_engine_core/genie_sim_engine_core/schema/scene.py` |
| 接触发布 | `source/geniesim_ros/src/ros_ws/src/genie_sim_engine_core/src/realtime_ros_node.cpp` |
| Newton 传感器限制 | `source/geniesim_ros/src/ros_ws/src/genie_sim_engine_newton/docs/ovrtx_sync.md` |
| G2 机器人配置 | `source/data_collection/config/robot_cfg/G2_crsB_omnipicker.json` |
| G2 场景 | `source/geniesim_ros/src/ros_ws/src/genie_sim_bringup/config/scene_flat_g2_op.yaml` |
| 相机 YAML | `source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/llm_task/wuji_ipc/cameras.yaml` |
| HAL 消息 | `source/data_collection/common/aimdk/protocol/hal/sensors/` |
