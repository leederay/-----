"""
AirSim 深度图获取客户端
封装 AirSim API，提供实时深度图获取与预处理功能
"""

import airsim
import numpy as np
import cv2
import time


class AirSimDepthClient:
    """
    AirSim 深度图客户端
    负责与 AirSim/Unreal Engine 通信，获取深度图像并转换为实际距离
    """

    def __init__(self, ip="127.0.0.1", port=41451, vehicle_name=""):
        self.ip, self.port, self.vehicle_name = ip, port, vehicle_name
        self.client = None
        self._connected = False
        self._ignore_collision = None  # 用于忽略 reset/teleport 残留的碰撞状态

    def connect(self):
        """连接到 AirSim 仿真环境"""
        try:
            self.client = airsim.MultirotorClient(ip=self.ip, port=self.port)
            self.client.confirmConnection()
            self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
            self.client.armDisarm(True, vehicle_name=self.vehicle_name)
            self._connected = True
            print("[AirSim] 连接成功，API 控制已启用")
            return True
        except Exception as e:
            print(f"[AirSim] 连接失败: {e}")
            self._connected = False
            return False

    def disconnect(self):
        """断开连接并释放控制"""
        if not self.client or not self._connected:
            return
        try:
            self.client.armDisarm(False, vehicle_name=self.vehicle_name)
            self.client.enableApiControl(False, vehicle_name=self.vehicle_name)
            print("[AirSim] 已断开连接")
        except Exception as e:
            print(f"[AirSim] 断开连接时出错: {e}")
        finally:
            self._connected = False
            self.client = None

    def takeoff(self, timeout_sec=10):
        """无人机起飞"""
        if not self._connected:
            print("[AirSim] 未连接，无法起飞")
            return False
        try:
            self.client.takeoffAsync(timeout_sec=timeout_sec, vehicle_name=self.vehicle_name).join()
            print("[AirSim] 起飞完成")
            return True
        except Exception as e:
            print(f"[AirSim] 起飞失败: {e}")
            return False

    def land(self, timeout_sec=10):
        """无人机降落"""
        if not self._connected:
            return False
        try:
            self.client.landAsync(timeout_sec=timeout_sec, vehicle_name=self.vehicle_name).join()
            print("[AirSim] 降落完成")
            return True
        except Exception as e:
            print(f"[AirSim] 降落失败: {e}")
            return False

    def get_depth_image(self, camera_name="0", image_type=2):
        """
        获取深度图像

        Args:
            camera_name: 相机名称/ID
            image_type: 深度图类型 (DepthPlanner 或 DepthPerspective)

        Returns:
            depth_meter: np.ndarray, 以米为单位的深度图 (H, W)
        """
        if not self._connected:
            return None
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest(camera_name, image_type, pixels_as_float=True, compress=False)
            ], vehicle_name=self.vehicle_name)
            if not responses:
                return None
            depth_meter = np.nan_to_num(np.array(airsim.get_pfm_array(responses[0]), dtype=np.float32),
                                        nan=100.0, posinf=100.0, neginf=0.1)
            return np.clip(depth_meter, 0.1, 100.0)
        except Exception as e:
            print(f"[AirSim] 获取深度图失败: {e}")
            return None

    def get_scene_image(self, camera_name="0"):
        """获取场景图像 (用于可视化)"""
        if not self._connected:
            return None
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest(camera_name, airsim.ImageType.Scene,
                                    pixels_as_float=False, compress=False)
            ], vehicle_name=self.vehicle_name)
            if responses:
                r = responses[0]
                return np.frombuffer(r.image_data_uint8, dtype=np.uint8).reshape(r.height, r.width, 3)
            return None
        except Exception as e:
            print(f"[AirSim] 获取场景图失败: {e}")
            return None

    def send_velocity_command(self, vx, vy, vz, yaw_rate=0.0, duration=0.05):
        """
        发送速度控制指令

        Args:
            vx: 前向速度 (m/s, 机体坐标系)
            vy: 右向速度 (m/s, 机体坐标系)
            vz: 下向速度 (m/s, 机体坐标系)
            yaw_rate: 偏航角速度 (度/秒，正值为顺时针)
            duration: 指令持续时间
        """
        if not self._connected:
            return
        try:
            self.client.moveByVelocityBodyFrameAsync(
                vx, vy, vz, duration,
                yaw_mode=airsim.YawMode(is_rate=True, yaw_or_rate=np.deg2rad(yaw_rate)),
                vehicle_name=self.vehicle_name
            )
        except Exception as e:
            print(f"[AirSim] 发送速度指令失败: {e}")

    def _reacquire_control(self):
        """重新获取 API 控制权并解锁"""
        self.client.enableApiControl(True, vehicle_name=self.vehicle_name)
        self.client.armDisarm(True, vehicle_name=self.vehicle_name)

    def _snapshot_collision(self):
        """获取当前碰撞信息的签名，用于后续忽略残留碰撞"""
        try:
            info = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
            if not info.has_collided:
                return None
            pt = info.impact_point
            return {
                'object_name': getattr(info, 'object_name', ''),
                'impact_point': (round(pt.x_val, 2), round(pt.y_val, 2), round(pt.z_val, 2))
            }
        except Exception:
            return None

    def _try_clear_collision(self):
        """尝试清除碰撞状态，并记录需要忽略的旧碰撞签名"""
        try:
            self.client.simClearCollisionHasOccurred(vehicle_name=self.vehicle_name)
        except Exception:
            pass
        self._ignore_collision = self._snapshot_collision()
        if self._ignore_collision:
            print(f"[AirSim] 记录残留碰撞状态: {self._ignore_collision['object_name']}")

    def teleport_to_pose(self, position, yaw_deg=0.0):
        """
        直接瞬移到指定位置和朝向（忽略碰撞体）

        Args:
            position: (x, y, z) NED 坐标
            yaw_deg: 偏航角，单位度
        """
        if not self._connected:
            return False
        try:
            yaw = np.deg2rad(yaw_deg)
            pose = airsim.Pose(
                airsim.Vector3r(position[0], position[1], position[2]),
                airsim.Quaternionr(
                    0, 0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)
                )
            )
            self.client.simSetVehiclePose(
                pose, True, self.vehicle_name
            )
            time.sleep(0.2)
            self._reacquire_control()
            self._try_clear_collision()
            print(f"[AirSim] 已瞬移到 ({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f}) "
                  f"Yaw: {yaw_deg:.1f}°")
            return True
        except Exception as e:
            print(f"[AirSim] 瞬移失败: {e}")
            return False

    def reset_simulation(self):
        """
        重置仿真环境，将无人机重置到 settings.json 中定义的初始位置和姿态
        调用后需重新 enableApiControl 和 armDisarm
        """
        if not self._connected:
            return False
        try:
            self.client.reset()
            time.sleep(0.3)
            self._reacquire_control()
            self._try_clear_collision()
            print("[AirSim] 仿真已重置，无人机回到初始位置")
            return True
        except Exception as e:
            print(f"[AirSim] 重置失败: {e}")
            self._connected = False
            return False

    def emergency_reset(self):
        """
        强制重置仿真环境：无视当前连接状态，执行底层重置后恢复控制
        适用于无人机卡死、通信中断等异常场景
        """
        print("[EMERGENCY] 开始强制重置...")
        try:
            if self.client:
                try:
                    self.client.moveByVelocityBodyFrameAsync(
                        0, 0, 0, 0.5,
                        yaw_mode=airsim.YawMode(is_rate=False, yaw_or_rate=0),
                        vehicle_name=self.vehicle_name)
                except Exception:
                    pass
                try:
                    self.client.armDisarm(False, vehicle_name=self.vehicle_name)
                except Exception:
                    pass
                self.client.reset()
            else:
                self.client = airsim.MultirotorClient(ip=self.ip, port=self.port)
                self.client.confirmConnection()
                self.client.reset()
            time.sleep(0.5)
            self._reacquire_control()
            self._try_clear_collision()
            self._connected = True
            print("[EMERGENCY] 强制重置成功，控制已恢复")
            return True
        except Exception as e:
            print(f"[EMERGENCY] 强制重置失败: {e}")
            return False

    def get_odometry(self):
        """获取无人机当前位姿与速度信息"""
        if not self._connected:
            return None
        try:
            k = self.client.getMultirotorState(vehicle_name=self.vehicle_name).kinematics_estimated
            return {
                'position': (k.position.x_val, k.position.y_val, k.position.z_val),
                'orientation': (k.orientation.w_val, k.orientation.x_val,
                               k.orientation.y_val, k.orientation.z_val),
                'velocity': (k.linear_velocity.x_val, k.linear_velocity.y_val, k.linear_velocity.z_val)
            }
        except Exception as e:
            print(f"[AirSim] 获取里程计失败: {e}")
            return None

    def get_altitude(self):
        """获取无人机当前离地高度 (NED 坐标系 Z 轴取反, 单位: 米)"""
        odom = self.get_odometry()
        return -odom['position'][2] if odom else None

    def check_collision(self):
        """
        检查无人机是否发生碰撞，自动过滤 reset/teleport 后残留的碰撞状态

        Returns:
            dict: 碰撞信息，包含 has_collided, object_name, impact_point, normal
        """
        if not self._connected:
            return {'has_collided': False}
        try:
            info = self.client.simGetCollisionInfo(vehicle_name=self.vehicle_name)
            if not info.has_collided:
                return {'has_collided': False, 'object_name': getattr(info, 'object_name', ''),
                        'impact_point': (0, 0, 0), 'normal': (0, 0, 0)}

            object_name = getattr(info, 'object_name', '')
            impact_point = (round(info.impact_point.x_val, 2),
                            round(info.impact_point.y_val, 2),
                            round(info.impact_point.z_val, 2))

            # 过滤 reset/teleport 残留的碰撞签名
            if self._ignore_collision is not None:
                if (self._ignore_collision['object_name'] == object_name and
                        self._ignore_collision['impact_point'] == impact_point):
                    return {'has_collided': False, 'object_name': object_name,
                            'impact_point': impact_point, 'normal': (0, 0, 0)}

            return {
                'has_collided': True,
                'object_name': object_name,
                'impact_point': impact_point,
                'normal': (info.normal.x_val, info.normal.y_val, info.normal.z_val),
            }
        except Exception as e:
            print(f"[AirSim] 碰撞检测失败: {e}")
            return {'has_collided': False}


class DepthPreprocessor:
    """
    深度图预处理器
    提供快速、轻量级的深度图处理功能
    """

    @staticmethod
    def resize_depth(depth, target_width=256, target_height=144):
        """将深度图缩放到目标尺寸以降低计算量"""
        return None if depth is None else cv2.resize(depth, (target_width, target_height),
                                                      interpolation=cv2.INTER_NEAREST)

    @staticmethod
    def _compute_sectors(depth, num_sectors, axis):
        """
        将深度图沿指定轴划分为扇区，计算每个扇区的中位数和第5百分位深度

        Args:
            depth: 深度图 (H, W)
            num_sectors: 扇区数量
            axis: 0=垂直分区(按行切), 1=水平分区(按列切)

        Returns:
            sector_means, sector_mins: 各扇区中位数和第5百分位列表
        """
        if depth is None:
            return None, None
        size = depth.shape[axis]
        sector_size = size // num_sectors
        means, mins = [], []
        for i in range(num_sectors):
            start = i * sector_size
            end = (i + 1) * sector_size if i < num_sectors - 1 else size
            sector = depth[start:end, :] if axis == 0 else depth[:, start:end]
            means.append(float(np.median(sector)))
            mins.append(float(np.percentile(sector, 5)))
        return means, mins

    @staticmethod
    def sector_depths(depth, num_sectors=5):
        """
        将深度图水平划分为扇区，计算每个扇区的平均/最小深度

        Returns:
            sector_means: 每个扇区的中位深度列表
            sector_mins: 每个扇区的第5百分位深度列表
        """
        return DepthPreprocessor._compute_sectors(depth, num_sectors, axis=1)

    @staticmethod
    def vertical_sector_depths(depth, num_v_sectors=3):
        """
        将深度图垂直划分为上/中/下区域，返回各区域深度

        Returns:
            v_sector_means, v_sector_mins
        """
        return DepthPreprocessor._compute_sectors(depth, num_v_sectors, axis=0)

    @staticmethod
    def create_colormap_depth(depth, max_depth=50.0):
        """创建深度图伪彩色可视化 (近=红色，远=蓝色)"""
        if depth is None:
            return None
        depth_norm = (np.clip(depth, 0.1, max_depth) / max_depth * 255).astype(np.uint8)
        return cv2.applyColorMap(255 - depth_norm, cv2.COLORMAP_JET)

    @staticmethod
    def _dist_color(dist, safe_dist, critical_dist, safe_color=(0, 255, 0),
                    caution_color=(0, 165, 255), critical_color=(0, 0, 255)):
        """根据距离返回对应颜色"""
        if dist < critical_dist:
            return critical_color
        elif dist < safe_dist:
            return caution_color
        return safe_color

    @staticmethod
    def draw_sector_overlay(color_img, sector_means, safe_dist, critical_dist, num_sectors=5,
                            v_sector_means=None, v_safe_dist=None, v_critical_dist=None):
        """
        在彩色深度图上绘制扇区信息 (支持垂直扇区显示)

        Args:
            color_img: 彩色深度图
            sector_means: 各扇区平均深度
            safe_dist: 安全距离
            critical_dist: 危险距离
            num_sectors: 扇区数
            v_sector_means: 垂直扇区平均深度 (可选)
            v_safe_dist: 垂直安全距离 (可选)
            v_critical_dist: 垂直危险距离 (可选)

        Returns:
            overlay: 带标注的图像
        """
        if color_img is None or sector_means is None:
            return None

        h, w = color_img.shape[:2]
        overlay = color_img.copy()
        sector_width = w // num_sectors
        h_names = ["L", "CL", "C", "CR", "R"]

        # 绘制水平扇区
        for i in range(num_sectors):
            x1 = i * sector_width
            x2 = (i + 1) * sector_width if i < num_sectors - 1 else w
            color = DepthPreprocessor._dist_color(sector_means[i], safe_dist, critical_dist)
            cv2.rectangle(overlay, (x1, 0), (x2, h), color, 2)
            cv2.putText(overlay, f"{h_names[i]}:{sector_means[i]:.1f}m", (x1 + 5, 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # 绘制垂直扇区
        if v_sector_means is not None and v_safe_dist is not None and v_critical_dist is not None:
            num_v = len(v_sector_means)
            sector_height = h // num_v
            v_names = ["U", "M", "D"]
            for i in range(num_v):
                y1 = i * sector_height
                y2 = (i + 1) * sector_height if i < num_v - 1 else h
                v_color = DepthPreprocessor._dist_color(v_sector_means[i], v_safe_dist,
                                                         v_critical_dist, (255, 255, 0))
                cv2.rectangle(overlay, (w - 50, y1), (w, y2), v_color, 2)
                cv2.putText(overlay, f"{v_names[i]}:{v_sector_means[i]:.1f}", (w - 48, y1 + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, v_color, 1)

        return overlay
