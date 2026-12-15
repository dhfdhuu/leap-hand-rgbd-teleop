# LEAP Dex | Windows 摄像头遥操作

独立目录 `D:\yybsuan\leap_dex`，不需要启动旧版 `leap_lite`。硬件为 LEAP V1 Lite 右手、XL330-M288-T 16 轴、COM13、4 Mbps、Protocol 2.0。仅支持经过核实的 0 到 15 号和模式 5。不自动改 EEPROM、ID 或工作模式。

## 首次使用

1. 双击 **Preview.cmd**。不打开串口。左侧为镜像画面，右侧为右手 URDF 指骨中心线正面、侧面投影和求解角度，不是实际位置。只让一只手完整入镜，手腕、五指可见，掌心朝摄像头。首次自动标定在最近 14 帧收集 12 个有效张手样本，最后 6 帧需连续通过；不必先按 C。
2. 默认 **DexPilot**，侧重捏合时的指尖关系。点 **Vector** 或按 V 比较腕部到四个指尖的向量映射；D 切回 DexPilot。切换后保留同一只手的参考，重新张手确认即可。参考姿态不等于电机零位。C 用来主动换手或重置参考，不是每次跟踪中断都要按。
3. 按 Esc 退出预览，等待相机释放。双击 **Check_Motors.cmd** 只读检查舵机，不使能。不要让旧版和新版、Wizard 同时占用串口。请确认四个指尖装配与活动余量，切勿带负载初测。
4. 固定机械手并清空活动区，确保随时能切断舵机电源。双击 **Start_LEAP.cmd**，等待张手就绪。窗口位于前台时按一次空格，机械手即开始主动对齐。保持张手不动，观察“对齐中”的到位数和最大误差。此时舵机已使能，即便对齐暂停也不能用手触碰。
5. 显示“遥操作中”后再小幅弯曲食指。对齐和遥操作期间均可再按一次空格停止卸力，松键不会停止。Esc 退出。重新启动时会重新对齐，不沿用上一次的实机姿态。运动期间禁用换模式和重置。
6. 跟踪中断、窗口失焦、通信或状态异常会请求停机。丢手后，同侧张手连续 6 帧通过姿态和关节稳定性检查，即可复用本次标定，不自动重新启动；需重新按空格。短时中断只保留参考，不保留旧动作。参考只存内存；换操作者时务必按 C。不能从左右手标签识别操作者身份。窗口无响应、异常运动或不能确认卸力时直接切断舵机电源。不要强扳关节。

## RealSense RGB-D 实机与实验

一次只开一个入口。`Preview_RGBD.cmd` 用实机相同的深度门槛预览，不连接串口。退出后用 `Check_Motors.cmd` 只读检查，再用 `Start_RGBD.cmd` 连接 D435 和 COM13。按空格后执行与普通 RGB 版相同的 16 轴主动对齐（30°/s）和绝对角度遥操作（90°/s）。`H` 只切换显示，不改变控制数据源。深度失效会请求停机，重新张手后必须再次按空格。

`RGBD_Lab.cmd` 保留原有纯对照模式，不打开串口，不能启动舵机。`Tab` 比较同帧的两套求解结果，`G` 启动分动作对照，`S` 保存总统计，`Esc` 退出。详见 [实验记录](RGBD.md)。`Start_LEAP.cmd` 和 `Preview.cmd` 仍使用普通 RGB。

## 与上游的关系

使用 [dexsuite/dex-retargeting](https://github.com/dexsuite/dex-retargeting/tree/3f56141bc8bd2760d5e452e382937269554ebb21) 的 `RetargetingConfig`、`SeqRetargeting`、`VectorOptimizer` 和 `DexPilotOptimizer`，从 `source/` 加载原始 Python 源码与 LEAP 右手的两份 YAML。许可随上游包保留。不是手势分类器或旧角度回归模型。

- `solver.py`：在未翻转图像上检测，归一化手性后建立腕部坐标系。针对长指，先用各指节的夹角和伸展比例给出逐帧的解算范围，再按 LEAP 的指根与指骨长度构造向量。由上游优化器在这个范围内求解，不直接使用原始的腕到指尖缩放。DexPilot 还会检查图像里的指尖间距，只有在画面与三维空间均足够近时才允许吸合。此处为本项目适配层，不是上游原始策略。求解器原始顺序为 1,0,2,3,12,13,14,15,5,4,6,7,9,8,10,11，双向按名称映射。每次最多 48 次函数求值或 50 ms。
- 正面投影随画面中食指与小指的左右关系调整朝向，侧面向右为屈曲。镜像仅影响显示，不改变电机轴号。可先试“伸直、只弯食指、三指勾起、再伸直”，观察 ID 2、6、10 的符号和侧面弯曲。若方向错误，请勿启动实机。`vector_recheck.png` 和 `dexpilot_recheck.png` 为同一个勾指截图重建的模型投影，不是舵机实测。
- `right.urdf` 来自 [dexsuite/dex-urdf](https://github.com/dexsuite/dex-urdf/tree/f5e7132f22108164577fea4c25ef99b5cc0e1900/robots/hands/leap_hand)，授权见 `urdf_license.txt`。用 Pinocchio 计算指尖，不加载外观网格。显示仅为模型骨架投影，非 SAPIEN 动力学或碰撞模拟。
- `tracking.py`：使用 MediaPipe Tasks 的 `hand_landmarker.task` 获取 21 点世界坐标。普通 RGB 即可，不读取 D435i 的深度流。画面不保存。若相机不稳定或关键点不全，先调整照明和视角。
- `motors.py`：先以实测位置接管，再以每轴最高 30°/s 对齐人手映射出的绝对 IK 目标，保留 0.6° 关节限位余量。只在稳定张手时更新对齐目标；暂时不稳定时保持最后指令。目标相对启动时偏移超过 12°、10 秒未对齐或丢失跟踪会停止卸力。16 轴均需通过上一指令回读检查，指令和编码器实测角度与当前目标的偏差都不超过 3°，连续保持 0.2 秒后自动进入遥操作。实机目标不再加起始角差。右侧骨架显示模型目标，表格为实测值；这不等于实际指尖空间位置完全一致。
- 实机保护：全部 16 轴遥操作目标变化限速由 45°/s 提到 90°/s，单帧最多按 60 ms 计算。只改变软件目标，不写舵机速度寄存器或 EEPROM。保留逐轴 URDF 限位、目标电流 160 mA、看门狗 300 ms、电压、温度、报警、跟踪误差和反馈完整性检查。不保证接触力；无自碰撞检测。掉电或卸力时手指可能下落。未经实物动态验证，请勿无人值守运行。

## 复现

Git 仓库仅包含项目源码、脚本、测试、文档和附许可的 `right.urdf`。新检出不含本机运行环境、模型权重、第三方源码包、公开数据压缩包、截图、实验输出或日志。运行前在仓库根目录准备这些依赖：

- `source/dex-retargeting-3f56141bc8bd2760d5e452e382937269554ebb21/src/`：解压下方所述固定提交的上游源码，使目录结构与 `run.cmd` 一致。
- `hand_landmarker.task`：使用 Google 发布的 [Hand Landmarker float16 v1](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) 模型。普通预览、RGB-D 和实机入口都需要它。
- `GestureFlow.zip`：从下方固定提交下载源码 ZIP，仅 `replay.py` 和 `test_dex` 的公开样本测试需要，运行控制程序不需要。
- Windows 环境目录：使用 Conda 在 `runtime` 下准备 Python 3.11、Pinocchio 3.8.0 和 NumPy 2.2.6；使用该 Python 把 `requirements.txt` 安装到 `deps`（保留 Conda 的 NumPy 和 SciPy），CPU 版 PyTorch 及其依赖安装到 `torch_cpu`。已有本机环境可以直接沿用。

在本目录 PowerShell 使用 `run.cmd`，它仅为子进程配置 Windows DLL 和 Python 搜索路径，不需要激活 Conda。示例：

```powershell
.\run.cmd app.py --camera 0 --mode vector
.\run.cmd app.py --scan --port COM13
.\run.cmd app.py --live --port COM13 --camera 0 --mode dexpilot
.\run.cmd -m unittest -v test_dex
.\run.cmd replay.py
```

`replay.py` 用随包 [GestureFlow](https://github.com/Laidwin/GestureFlow/tree/0a0a53849deb0ca83cbe8327b21f67207ebfe3c5) 的 735 个公开关键点做回放。每份文件独立初始化，文件内按顺序、以假设的 30 Hz 处理；静态样本不等于连续视频。数据集没有原始图像坐标，用正交投影近似二维间距。`benchmark.json` 中 `median_pip_deg` 依次指食指、中指、无名指近端指间关节的求解角度中位数。耗时包含腕部坐标变换、求解与状态判断，不含摄像头、MediaPipe、显示或串口；距离只对应求解器模型，未使用实机偏置。与旧版独立单帧、不同标定基准的指标不能直接比较。

本机环境为 `runtime`（conda-forge Python 3.11、Pinocchio 3.8.0、NumPy 2.2.6），`torch_cpu`（PyTorch 2.6.0+cpu、SymPy 1.13.1、mpmath 1.3.0），`deps` 见 `requirements.txt`。CPU 路径通过 `MKL_THREADING_LAYER=SEQUENTIAL` 避免 Windows OpenMP 冲突。没有启用 CUDA。`upstream.zip` 保存已固定的上游源码版本。请勿用系统 Python 直接启动。
