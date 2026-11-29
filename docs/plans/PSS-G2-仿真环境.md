# PSS × Genie Sim G2 仿真环境

> 日期：2026-11-29
> 状态：**容器、Isaac Sim、ROS 2 workspace、G2 资产已就绪；首次 `scene_flat_g2_op` 启动到 ROS 图，但宿主机内存不足，未跑完整传感器循环**
> 主机：Windows 11，RTX 4070 Laptop 8 GB，17 GB RAM，Docker Desktop（WSL2）
> 目的：为 PSS 的 G2 适配提供可复现的仿真载体

---

## 1. 组件与版本

| 项 | 值 |
|---|---|
| Genie Sim 仓库 | `AgibotTech/genie_sim@4b0790e`（VERSION 3.6.0） |
| 机器人模型 | `AgibotTech/genie_sim_robot_model@fb6de33`（子模块） |
| 镜像 | `yonhdee/genie_sim:geniesim4` → 重 tag 为 `registry.agibot.com/genie-sim/geniesim4:latest` |
| 镜像大小 | 48.2 GB |
| Isaac Sim | 6.2.0（base `6.2.0.1`） |
| ROS 2 | Jazzy |
| 容器内 Python | 3.12.3 |
| 容器名 | `geniesim` |
| 仓库挂载 | `D:/PublicSemanticSpace/_external/agibot/genie_sim` → `/workspace` |
| 缓存 | `D:/Docker/geniesim-cache` → `/home/isaac-sim/.cache` 等 |
| 宿主机 CLI | `_external/agibot/venv`（Python 3.12.13）+ `geniesim_cli 3.6.0` |

---

## 2. 已验证

| 检查 | 结果 |
|---|---|
| Docker daemon | ✅ |
| 容器内 GPU | ✅ `NVIDIA GeForce RTX 4070 Laptop GPU, 8188 MiB, 616.64` |
| Isaac Sim headless | ✅ `SimulationApp({"headless": True})` → `ISAAC_APP_OK`（约 25 s 启动） |
| Warp / CUDA | ✅ Warp 1.17.0，`cuda:0` sm_89，CUDA Toolkit 12.9 |
| ROS 2 | ✅ `ros2 --help` 正常，`ROS_DISTRO=jazzy` |
| Genie Sim CLI | ✅ 容器内 `/home/isaac-sim/.local/bin/geniesim` |
| 已安装包 | ✅ `geniesim` / `geniesim_cli` / `geniesim_benchmark` / `geniesim_ros` 3.6.0 |
| ROS 2 workspace | ✅ `geniesim ros build dev`：**16 个包，7 分 51 秒**，`--parallel-workers 2` |
| `ros2 pkg list` | ✅ 15 个 `genie_sim_*` 包（bringup / client / common / control / controllers / engine_core / engine_isaacsim / engine_libuipc / engine_newton / moveit / moveit_plugins / planning / render / robot_model / rviz_plugins） |
| 构建告警 | `genie_sim_engine_core` 只有 `gazebo_msgs` 的 CMake 弃用警告，不是错误 |
| 缺失包 | `geniesim_assets`（out-of-band，需单独下载） |

启动日志末尾出现 `GENIESIM_READY`，说明 entrypoint 已完成 tier-1 editable 安装。

---

## 3. 启动 / 进入 / 停止

### 启动（headless）

```powershell
powershell -ExecutionPolicy Bypass -File D:/PublicSemanticSpace/scripts/geniesim/run_headless.ps1
```

脚本会：
1. 创建 Isaac 缓存目录；
2. `docker rm -f geniesim`（如存在）；
3. `docker run -d --gpus all --privileged`，挂载仓库与缓存；
4. 等待日志出现 `GENIESIM_READY`；
5. 在容器内跑 `nvidia-smi`。

### 进入容器

```powershell
powershell -ExecutionPolicy Bypass -File D:/PublicSemanticSpace/scripts/geniesim/exec.ps1
```

或直接：

```bash
MSYS_NO_PATHCONV=1 docker exec -it -u 1000:1000 -e HOME=/home/isaac-sim -w /workspace geniesim bash -l
```

**Windows 注意**：Git Bash 会把容器内的 `/home/...` 参数错误转换成 `C:/Program Files/Git/...`，所以 `docker exec` 命令必须加 `MSYS_NO_PATHCONV=1`。

### 停止

```bash
docker stop geniesim && docker rm geniesim
```

---

## 4. 已知问题

| 问题 | 影响 | 处理 |
|---|---|---|
| `docker ps` 显示 `unhealthy` | 无功能影响 | 镜像的 healthcheck 固定找 `/isaac-sim/.nvidia-omniverse/logs/Kit/**/kit_*.log` 里的 `App is loaded.`；我们的日志路径不同。可忽略，或在启动脚本里加 `--no-healthcheck`。 |
| `geniesim_assets` 缺失 | `geniesim status` 警告；benchmark/场景资产不可用 | 下一步用 `geniesim assets download` 拉单个 G2 任务闭包（见 §5）。 |
| libuipc 不可用 | 可选的原生 IPC 运行时；不影响相机/关节/接触 | 预构建镜像里的 wheel 与 pin 不匹配；需要时可 `geniesim bootstrap --libuipc-only` 或本地重建。 |
| 磁盘仅剩 21 GB（98%） | 资产闭包 + Isaac 缓存会很快吃满 | 只拉一个任务闭包；缓存固定在 `D:/Docker/geniesim-cache`；必要时清理未使用镜像（先列清单，不擅自删）。 |
| WSL 内存上限 | 构建峰值 6.66 GiB，宿主曾低至 0.4 GB 空闲 | `~/.wslconfig` 已改为 10 GB / 8 CPU / 8 GB swap；构建时还要限制并行度（见 §4.1）。 |
| `source/*/VERSION` 符号链接 | Windows 检出成文本 `../../VERSION`，导致 pip 失败 | 已替换为 `3.6.0`（仅 `_external` 克隆，不影响上游）。 |
| PowerShell 把 `docker logs` 的 stderr 当错误 | 启动脚本误报失败 | 已把 `$ErrorActionPreference` 改为 `Continue`；容器实际正常。 |

### 4.1 内存事故与恢复（2026-11-29）

- **现象**：`geniesim ros build dev` 进行到 `engine_core` / `robot_model` / `control` 时，容器内存 6.66 / 7.62 GiB，宿主空闲降到 **0.4 GB**；Claude Code 自动终止了后台构建任务（不是编译错误）。
- **处理**：`docker kill geniesim` → `wsl --shutdown`，宿主空闲恢复到 **7.1 GB**；容器已停止，镜像/仓库/脚本/文档都保留。
- **当前构建产物**：`devel` 289 KB、`devel_build` 28 MB；只有 `genie_sim_common` / `genie_sim_planning` / `genie_sim_client` 完成，其余未完成。
- **恢复顺序（需用户确认后再跑）**：
  1. 限制并行度：`MAKEFLAGS=-j4`、`CMAKE_BUILD_PARALLEL_LEVEL=4`；colcon 如支持再加 `--parallel-workers 2`；
  2. 先 `geniesim ros build cleanup` 清掉半成品；
  3. 再 `geniesim ros build dev`；
  4. 构建期间不要同时开 Isaac GUI、浏览器大页面或其他 WSL 重负载。
- **恢复结果**：`commands/ros.py` 的 `_COMMON_BUILD_ARGS` 从硬编码 `--parallel-workers 8` 改为读 `GENIESIM_BUILD_PARALLEL_WORKERS`（默认 2）；本次用 **2 包 × `MAKEFLAGS=-j4`** 重编，7 分 51 秒完成 16 个包，宿主内存没有再触发保护。
- **不要把 WSL 内存调到 12 GB 以上**：宿主只有 17 GB，VM 越大，Windows 侧越容易被压到 0.4 GB。

---

## 5. 资产（下一步）

`geniesim assets` 可以从 ModelScope / HuggingFace 拉任务资产闭包：

```bash
# 宿主机 venv
geniesim assets plan g2op_manip_open_door
# 1 tasks; 192 files; 5.61 GiB logical / 4.54 GiB unique

geniesim assets download g2op_manip_open_door \
  --dest D:/PublicSemanticSpace/_external/agibot/assets \
  --source modelscope --workers 8
```

- 选 `g2op_manip_open_door` 是因为它是目前查到的 G2 任务里较小的（4.54 GiB unique）。
- `g2crsb90d_sandbox_home_clear_table` 需要 8.71 GiB unique，磁盘更紧。
- 下载后还需让容器看到资产：设置 `GENIESIM_ASSETS_PATH` / `SIM_ASSETS`，或把资产目录挂到 `/geniesim_assets`。

**实际执行（2026-11-29）**：在容器内下载成功，落到 `/workspace/_assets`，再改名为 `/workspace/assets`（4.5 GB，337 files）；`geniesim_assets 4.0.0` 已 `pip install --user -e /workspace/assets`。闭包**不含** `scenes/GDK/demo.usda`，所以 `scene_pnp_g2_op` 仍不可用；`scene_flat_g2_op` 是 self-contained，可以启动。

### 5.1 首次起场景结果（`scene_flat_g2_op`）

```bash
source /opt/ros/jazzy/setup.bash
source /workspace/devel/setup.bash
cd /workspace
export GENIESIM_ASSETS_PATH=/workspace/assets
export SIM_ASSETS=/workspace/assets
ros2 launch genie_sim_bringup app.launch.py \
  scene:=scene_flat_g2_op \
  launcher_config:=launcher_ovrtx_isaac_physx \
  headless:=true
```

| 阶段 | 结果 |
|---|---|
| 资产解析 | ✅ `assets folder: /workspace/assets (local)` |
| 装配 | ✅ 生成 `assets/scenes/scene_flat_g2_op/{robot.urdf, robot_raw.urdf, scene.yaml}` |
| Isaac 引擎 | ✅ 启动到 `Simulation App Starting`，Warp 识别 `cuda:0` sm_89 |
| ROS 图 | ✅ `/joint_states`、`/robot_description`、`/tf`、`/tf_static` 出现 |
| 相机/接触 | ❌ 未观察到 `/genie_sim/head_front_camera_rgb`、`/contact_states` |
| 宿主机内存 | ⚠️ 降到 **0.5 GB**，容器被主动 `docker kill`（exit 137） |
| 恢复 | `wsl --shutdown` 后宿主空闲回到 **7.7 GB** |

**结论**：环境能装配、能起 Isaac 引擎、能发关节/TF；但在这台 17 GB RAM + 8 GB VRAM 的机器上，Isaac 6.2 RT Engine + OVRtx 渲染 + 相机不足以稳定跑完。下一步优先试低内存路径，而不是继续加负载。

**待试路径**：
1. `launcher_newton_mjwarp`（Kit-free 物理，内存更低；相机仍走 OVRtx）。
2. 自定义 launcher，`renders: []` 或 `render_mode:=offline`，先验证 `/joint_states` + `/contact_states`，再加相机。
3. 降低相机分辨率/帧率，减少 render buffer。
4. 启动前关闭宿主其他重负载应用（Orca / 浏览器 / 豆包等）。

### 5.2 B1：Vulkan 探测结果（2026-11-29）

在镜像里用 `--entrypoint bash` 直接探测，不经过 Genie Sim entrypoint：

| 检查 | 结果 |
|---|---|
| `nvidia-smi` | ✅ RTX 4070 Laptop 8 GB，驱动 616.64 |
| `/dev/dxg` | ✅ 存在（WSL GPU 半虚拟化设备） |
| `/dev/dri`、`/dev/nvidia*` | ❌ 不存在 |
| `/proc/driver/nvidia/version` | ❌ 不存在 |
| `libcuda.so.1` / `libnvidia-ml.so.1` | ✅ 已挂载 |
| `libGLX_nvidia.so.0` / `libnvidia-glcore.so.*` | ❌ 不存在 |
| `/usr/share/vulkan/icd.d` | ❌ 不存在 |
| `vulkaninfo --summary` | ❌ `vkCreateInstance failed with ERROR_INCOMPATIBLE_DRIVER` |
| `NVIDIA_DRIVER_CAPABILITIES=all` | ❌ 仍然没有 graphics libs |

**结论**：Docker Desktop（WSL2 后端）只把 **CUDA/compute** 传进容器，不传 Vulkan/OpenGL 图形栈。Isaac 的 PhysX/Warp 物理可以跑，但 **RTX 渲染、OVRtx 相机、depth/segmentation 都不可用**。这不是 Genie Sim 的 bug，是宿主平台限制。

**可选路径**：

1. **物理-only**：自定义 launcher，`renders: []` 或去掉相机，先验证 `/joint_states` + `/contact_states`；适合 PSS 状态层适配，但没有视觉。
2. **换 Linux GPU 宿主**（裸机 Ubuntu / 云 GPU，带 NVIDIA 图形驱动 + Docker）：Vulkan 可用，完整传感器套件可跑。
3. **WSL2 原生（不用 Docker）+ WSLg**：在 WSL2 Ubuntu 里直接装 Isaac Sim + ROS 2；WSLg 提供图形，但 Genie Sim 官方只支持 Docker 路径，属于非支持配置。
4. **Windows 原生 Isaac Sim 只做渲染**：PSS 的 `pss/isaac` 原生路径可用，但不是 Genie Sim/G2 ROS 栈。
5. **软件 Vulkan（lavapipe）**：RTX 渲染器不认，不建议。

---

## 6. 复现命令

```bash
# 1) 拉镜像
docker pull yonhdee/genie_sim:geniesim4
docker tag yonhdee/genie_sim:geniesim4 registry.agibot.com/genie-sim/geniesim4:latest

# 2) 启动
powershell -ExecutionPolicy Bypass -File D:/PublicSemanticSpace/scripts/geniesim/run_headless.ps1

# 3) 验证 GPU
MSYS_NO_PATHCONV=1 docker exec -u 1000:1000 -e HOME=/home/isaac-sim geniesim nvidia-smi

# 4) 验证 Isaac
MSYS_NO_PATHCONV=1 docker exec -u 1000:1000 -e HOME=/home/isaac-sim geniesim bash -lc \
  'python3 -c "from isaacsim import SimulationApp; app=SimulationApp({\"headless\": True}); print(\"ISAAC_APP_OK\"); app.close()"'

# 5) 构建 ROS workspace
MSYS_NO_PATHCONV=1 docker exec -u 1000:1000 -e HOME=/home/isaac-sim -e GENIESIM_SKIP_AUTOBOOT=1 \
  geniesim bash -lc 'cd /workspace && geniesim ros build dev'
```

---

## 7. 与 PSS 的关系

- 当前只搭“载体”，不改 PSS 代码。
- 下一步才是：拉一个 G2 场景 → 验证 `pss/eval` 能不能消费 G2 的 obs/gt → 写 adapter。
- 本环境不涉及 R-Gate、真实数据或 capability claim。
