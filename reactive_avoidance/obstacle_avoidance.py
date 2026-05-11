"""
轻量级避障算法
基于深度图扇区分析的反应式避障控制器 (支持 3D: 左右 + 上下)
"""

import numpy as np
from reactive_avoidance.config import (
    SAFE_DISTANCE, CRITICAL_DISTANCE,
    MAX_SPEED, MIN_SPEED, MAX_YAW_RATE,
    MAX_VZ_SPEED, HEIGHT_SAFE_DISTANCE, HEIGHT_CRITICAL_DISTANCE,
    MIN_ALTITUDE, MAX_ALTITUDE,
    NUM_SECTORS, YAW_GAIN,
    YAW_SCALE_FACTOR, SPEED_FACTOR_SCALE, SPEED_FACTOR_OFFSET,
    ARRIVAL_THRESHOLD,
    VERTICAL_DEADZONE, ALTITUDE_TRACK_GAIN,
    BLOCKED_YAW_SEARCH_RATE, BLOCKED_YAW_SEARCH_FRAMES,
    MAX_DECEL, SPEED_LIMIT_DEPTH_RATIO
)

# 水平扇区索引常量
LEFT, CENTER_LEFT, CENTER, CENTER_RIGHT, RIGHT = 0, 1, 2, 3, 4
# 垂直扇区索引常量
UP, MID, DOWN = 0, 1, 2


class ReactiveAvoidanceController:
    """
    反应式避障控制器 (3D 版本)

    算法核心:
    1. 5个水平扇区 + 3个垂直扇区分析深度图
    2. 优先水平避障 (偏航转弯); 若左右均阻塞, 尝试垂直避障
    3. 前进速度根据正前方距离自适应调整
    """

    SECTOR_YAW_WEIGHTS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])

    def __init__(self):
        self.safe_distance = SAFE_DISTANCE
        self.critical_distance = CRITICAL_DISTANCE
        self.height_safe_distance = HEIGHT_SAFE_DISTANCE
        self.height_critical_distance = HEIGHT_CRITICAL_DISTANCE
        self.max_speed, self.min_speed = MAX_SPEED, MIN_SPEED
        self.max_yaw_rate, self.max_vz_speed = MAX_YAW_RATE, MAX_VZ_SPEED
        self.num_sectors = NUM_SECTORS
        self.alpha = 0.3  # 一阶低通滤波系数
        self.prev_yaw_rate = self.prev_speed = self.prev_vz = 0.0
        self.blocked_frame_count = 0

    def _compute_altitude_tracking(self, current_altitude, target_altitude):
        """计算目标高度跟踪的垂直速度 (NED: 正为下降)，含死区"""
        if current_altitude is None or target_altitude is None:
            return 0.0
        alt_error = target_altitude - current_altitude
        if abs(alt_error) < VERTICAL_DEADZONE:
            return 0.0
        return np.clip(-alt_error * ALTITUDE_TRACK_GAIN, -self.max_vz_speed, self.max_vz_speed)

    def _compute_vertical_avoidance(self, v_sector_means, v_sector_mins):
        """计算垂直避障速度，负值上升，正值下降，0 表示不动作"""
        if v_sector_means is None or len(v_sector_means) < 3:
            return 0.0

        up_dist, down_dist = v_sector_means[UP], v_sector_means[DOWN]
        up_min, down_min = v_sector_mins[UP], v_sector_mins[DOWN]

        up_safe = up_dist >= self.height_safe_distance and up_min >= self.height_critical_distance
        down_safe = down_dist >= self.height_safe_distance and down_min >= self.height_critical_distance

        # 上下均安全 → 选更开阔方
        if up_safe and down_safe:
            return -self.max_vz_speed if up_dist > down_dist else self.max_vz_speed
        if up_safe:
            return -self.max_vz_speed
        if down_safe:
            return self.max_vz_speed

        # 上下均不安全 → 选相对不那么危险的
        if up_dist > down_dist and up_min > self.height_critical_distance * 0.5:
            return -self.max_vz_speed * 0.5
        if down_dist > up_dist and down_min > self.height_critical_distance * 0.5:
            return self.max_vz_speed * 0.5

        return 0.0

    def _speed_alpha(self, target_speed, status):
        """非对称低通滤波: 减速快(高α)、加速慢(低α)"""
        if target_speed < self.prev_speed:
            return 1.0 if status in ("CRITICAL_TURN", "BLOCKED") else 0.8
        return self.alpha

    def compute_control(self, sector_means, sector_mins, v_sector_means=None, v_sector_mins=None,
                        current_altitude=None, target_altitude=None,
                        heading_error=None, distance_to_target=None):
        """
        计算避障控制指令 (3D)，支持目标方向引导与内嵌高度跟踪

        Returns:
            dict: forward_speed, yaw_rate, vertical_speed, obstacle_detected, target_sector, status
        """
        if sector_means is None or len(sector_means) != self.num_sectors:
            return {'forward_speed': 0.0, 'yaw_rate': 0.0, 'vertical_speed': 0.0,
                    'obstacle_detected': False, 'target_sector': CENTER, 'status': 'NO_DEPTH_DATA'}

        sector_means = np.array(sector_means)
        sector_mins = np.array(sector_mins)
        center_dist, center_min = sector_means[CENTER], sector_mins[CENTER]
        target_vz = 0.0

        # ===== 1. 障碍物检测 =====
        obstacle_in_center = center_dist < self.safe_distance or center_min < self.critical_distance

        if not obstacle_in_center:
            # 无障碍: 根据目标方向引导飞行
            status, target_sector = "CLEAR", CENTER

            # 航向控制
            target_yaw = np.clip(heading_error * 1.2, -self.max_yaw_rate, self.max_yaw_rate) \
                if heading_error is not None else 0.0

            # 航向对准因子: cos³精确转弯; 大偏差时允许反向飞行回追目标
            if heading_error is not None:
                cos_factor = np.cos(np.deg2rad(heading_error)) ** 3
                if cos_factor < 0:
                    # 目标在后方，允许反向飞行（最大反向速度限制为最大速度的 30%）
                    heading_align_factor = max(-0.3, cos_factor)
                else:
                    heading_align_factor = max(0.10, cos_factor)
            else:
                heading_align_factor = 1.0

            # 基于制动距离的接近限速: v ≤ sqrt(2*a*d_remaining)
            if distance_to_target is not None:
                d_to_stop = max(0.0, distance_to_target - ARRIVAL_THRESHOLD)
                safe_approach_speed = np.sqrt(2.0 * MAX_DECEL * d_to_stop) if d_to_stop > 0 else 0.0
                speed_limit = min(self.max_speed, safe_approach_speed)
            else:
                speed_limit = self.max_speed

            target_speed = min(speed_limit, self.max_speed * abs(heading_align_factor))
            if heading_align_factor < 0:
                target_speed = -target_speed
            target_speed = np.clip(target_speed, -self.max_speed * 0.3, self.max_speed)
            target_vz = self._compute_altitude_tracking(current_altitude, target_altitude)

        else:
            # ===== 2. 水平避障决策 =====
            left_score = (sector_means[LEFT] + sector_means[CENTER_LEFT]) / 2.0
            right_score = (sector_means[RIGHT] + sector_means[CENTER_RIGHT]) / 2.0
            left_safe = sector_means[LEFT] >= self.safe_distance or sector_means[CENTER_LEFT] >= self.safe_distance
            right_safe = sector_means[RIGHT] >= self.safe_distance or sector_means[CENTER_RIGHT] >= self.safe_distance

            if center_min < self.critical_distance:
                # CRITICAL 距离
                if left_safe or right_safe:
                    status = "CRITICAL_TURN"
                    if left_score > right_score:
                        target_sector = LEFT if sector_means[LEFT] > sector_means[CENTER_LEFT] else CENTER_LEFT
                    else:
                        target_sector = RIGHT if sector_means[RIGHT] > sector_means[CENTER_RIGHT] else CENTER_RIGHT
                else:
                    # 左右均不安全 → 垂直避障
                    target_sector = CENTER
                    target_vz = self._compute_vertical_avoidance(v_sector_means, v_sector_mins)
                    status = "VERTICAL_AVOID" if target_vz != 0.0 else "BLOCKED"
            else:
                # 警告距离
                target_sector = int(np.argmax(sector_means))
                if target_sector == CENTER and not left_safe and not right_safe and v_sector_means is not None:
                    target_vz = self._compute_vertical_avoidance(v_sector_means, v_sector_mins)
                    status = "VERTICAL_AVOID" if target_vz != 0.0 else "CAUTION"
                else:
                    status = "AVOID" if target_sector != CENTER else "CAUTION"

            # ===== 3. 控制量计算 =====
            target_yaw = np.clip(self.SECTOR_YAW_WEIGHTS[target_sector] * YAW_GAIN * YAW_SCALE_FACTOR,
                                 -self.max_yaw_rate, self.max_yaw_rate)

            if status in ("CRITICAL_TURN", "BLOCKED"):
                if status == "CRITICAL_TURN":
                    speed_factor = 0.02  # 极低速维持转向
                    self.blocked_frame_count = 0
                else:
                    speed_factor = 0.0
                    self.blocked_frame_count += 1
                    if self.blocked_frame_count >= BLOCKED_YAW_SEARCH_FRAMES:
                        target_speed = 0.0
                        target_yaw = BLOCKED_YAW_SEARCH_RATE
            else:
                self.blocked_frame_count = 0
                speed_factor = np.clip((center_dist - self.critical_distance) /
                                      (self.safe_distance - self.critical_distance), 0.0, 1.0)
                speed_factor = speed_factor * SPEED_FACTOR_SCALE + SPEED_FACTOR_OFFSET

            target_speed = self.min_speed + speed_factor * (self.max_speed - self.min_speed)

            # 避障状态下: 非垂直机动时做轻微高度跟踪
            if status not in ("VERTICAL_AVOID", "BLOCKED", "CRITICAL_TURN"):
                track_vz = self._compute_altitude_tracking(current_altitude, target_altitude)
                target_vz = (target_vz * 0.8 + track_vz * 0.2) if target_vz != 0.0 else track_vz

        # ===== 4. 前瞻速度限制 (基于前方最小深度) =====
        forward_indices = [CENTER_LEFT, CENTER, CENTER_RIGHT]
        min_forward_depth = min(sector_mins[i] for i in forward_indices)
        if min_forward_depth < self.safe_distance * SPEED_LIMIT_DEPTH_RATIO:
            d_available = max(0.5, min_forward_depth - self.critical_distance)
            target_speed = min(target_speed, np.sqrt(2.0 * MAX_DECEL * d_available))

        # ===== 5. 非对称低通滤波 =====
        alpha_speed = self._speed_alpha(target_speed, status)
        forward_speed = alpha_speed * target_speed + (1 - alpha_speed) * self.prev_speed
        yaw_rate = self.alpha * target_yaw + (1 - self.alpha) * self.prev_yaw_rate
        vertical_speed = self.alpha * target_vz + (1 - self.alpha) * self.prev_vz

        # ===== 6. 高度边界保护 =====
        if current_altitude is not None:
            if current_altitude <= MIN_ALTITUDE and vertical_speed > 0:
                vertical_speed, status = 0.0, "ALT_LIMIT_LOW"
            elif current_altitude >= MAX_ALTITUDE and vertical_speed < 0:
                vertical_speed, status = 0.0, "ALT_LIMIT_HIGH"

        self.prev_speed, self.prev_yaw_rate, self.prev_vz = forward_speed, yaw_rate, vertical_speed

        return {
            'forward_speed': float(forward_speed),
            'yaw_rate': float(yaw_rate),
            'vertical_speed': float(vertical_speed),
            'obstacle_detected': bool(obstacle_in_center),
            'target_sector': int(target_sector) if obstacle_in_center else CENTER,
            'status': status,
            'sector_depths': sector_means.tolist(),
            'v_sector_depths': v_sector_means if v_sector_means is not None else []
        }

    def compute_control_simple(self, sector_means):
        """简化版本 (仅水平避障)"""
        if sector_means is None:
            return 0.0, 0.0, 0.0
        center = sector_means[CENTER]
        if center >= self.safe_distance:
            return self.max_speed, 0.0, 0.0
        best_idx = int(np.argmax(sector_means))
        yaw = self.SECTOR_YAW_WEIGHTS[best_idx] * 20.0
        speed_factor = max(0.0, (center - self.critical_distance) /
                           (self.safe_distance - self.critical_distance))
        return float(self.min_speed + speed_factor * (self.max_speed - self.min_speed)), float(yaw), 0.0

    def reset(self):
        """重置控制器状态"""
        self.prev_yaw_rate = self.prev_speed = self.prev_vz = 0.0
        self.blocked_frame_count = 0
