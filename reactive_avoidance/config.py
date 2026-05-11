"""
避障算法配置文件
"""

# AirSim 连接配置
AIRSIM_IP = "127.0.0.1"
AIRSIM_PORT = 41451
VEHICLE_NAME = ""

# 深度图配置
DEPTH_CAMERA_NAME = "0"
IMAGE_TYPE_DEPTH = 2  # AirSim.ImageType.DepthPlanar (旧版为 DepthPlanner)
IMAGE_TYPE_SCENE = 0  # AirSim.ImageType.Scene

# 深度图尺寸 (可根据AirSim设置调整)
DEPTH_WIDTH = 256
DEPTH_HEIGHT = 144

# 起点与终点 (AirSim NED 坐标系: x, y, z; z 向下为正, 负值表示离地高度)
START_POS = (0.0, 3.0, -10.0)   # 起点 [0, 3, -15]
END_POS = (125.0, 30.0, -5.0)   # 终点 [125, 3, -12]
ARRIVAL_THRESHOLD = 3.0         # 到达终点的平面距离阈值 (米)

# 避障参数
SAFE_DISTANCE = 8.0       # 安全距离阈值 (米)
CRITICAL_DISTANCE = 4.0   # 危险距离阈值 (米)
MAX_SPEED = 20.0          # 最大前进速度 (m/s)
MIN_SPEED = 0.0           # 最小前进速度 (m/s), 0 表示允许完全悬停
MAX_YAW_RATE = 30.0       # 最大偏航角速度 (度/秒)

# 高度控制参数 (AirSim 使用 NED 坐标系: z 向下为正)
MAX_VZ_SPEED = 2.0        # 最大垂直速度 (m/s), 正值下降, 负值上升
HEIGHT_SAFE_DISTANCE = 6.0      # 垂直方向安全距离
HEIGHT_CRITICAL_DISTANCE = 3.0  # 垂直方向危险距离

# 高度边界保护 (单位: 米, 正值表示离地高度)
MIN_ALTITUDE = 0.0        # 最低允许离地高度
MAX_ALTITUDE = 100.0      # 最高允许离地高度

# 垂直控制参数
VERTICAL_DEADZONE = 0.5   # 高度跟踪死区 (米), 偏差小于此值时不修正
ALTITUDE_TRACK_GAIN = 0.2 # 目标高度跟踪增益 (m/s 每米偏差)

# 碰撞检测与恢复
COLLISION_BACKOFF_SPEED = 3.0    # 碰撞后退速度 (m/s)
COLLISION_BACKOFF_DURATION = 1.0 # 碰撞后退持续时间 (秒)
BLOCKED_YAW_SEARCH_RATE = 10.0   # BLOCKED 状态下原地旋转搜索偏航率 (度/秒)
BLOCKED_YAW_SEARCH_FRAMES = 20   # 进入 BLOCKED 后等待多少帧后开始旋转搜索

# 前瞻速度限制 (基于障碍物距离的主动减速)
MAX_DECEL = 6.0              # 假设最大减速度 (m/s²), 用于安全速度计算
SPEED_LIMIT_DEPTH_RATIO = 2.0  # 当前方最小深度 < safe_distance * 此值时开始限速

# 故障保护参数
MAX_CONSECUTIVE_FAILURES = 10   # 连续深度图获取失败次数上限，超过后悬停
EMERGENCY_LAND_FAILURES = 30    # 连续失败次数达到此值后紧急降落

# 扇区配置 (将深度图水平划分为 N 个扇区)
NUM_SECTORS = 5           # 扇区数量: 左, 中左, 中, 中右, 右
SECTOR_NAMES = ["Left", "Center-Left", "Center", "Center-Right", "Right"]

# 垂直分区配置
NUM_V_SECTORS = 3         # 垂直扇区: 上, 中, 下
V_SECTOR_NAMES = ["Up", "Mid", "Down"]

# 控制增益
FORWARD_GAIN = 0.8        # 前进速度增益
YAW_GAIN = 2.0            # 偏航控制增益

# 控制常量
YAW_SCALE_FACTOR = 30.0
SPEED_FACTOR_SCALE = 0.5
SPEED_FACTOR_OFFSET = 0.5

# 运行频率
CONTROL_RATE = 20         # 控制频率 (Hz)

# 调试与可视化
# 注意: settings.json 已设为 NoDisplay 无界面模式
# 如不需要本地 cv2 窗口可视化，请将 SHOW_DEPTH_VIS 设为 False
DEBUG = True
SHOW_DEPTH_VIS = True
VIS_WAIT_KEY = 1
