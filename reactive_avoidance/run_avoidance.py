"""
避障算法运行入口
启动 AirSim 连接，运行实时避障循环 (支持全局目标点引导)

用法:
  python -m reactive_avoidance.run_avoidance       (推荐)
  cd .. && python reactive_avoidance/run_avoidance  (也可)
"""

import sys
from pathlib import Path

# 将项目根目录加入导入路径
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import time
import cv2
import numpy as np

from reactive_avoidance.airsim_depth_client import AirSimDepthClient, DepthPreprocessor
from reactive_avoidance.obstacle_avoidance import ReactiveAvoidanceController
from reactive_avoidance.config import (
    AIRSIM_IP, AIRSIM_PORT, VEHICLE_NAME,
    DEPTH_CAMERA_NAME, IMAGE_TYPE_DEPTH,
    DEPTH_WIDTH, DEPTH_HEIGHT,
    CONTROL_RATE, DEBUG, SHOW_DEPTH_VIS,
    MAX_CONSECUTIVE_FAILURES, EMERGENCY_LAND_FAILURES,
    START_POS, END_POS, ARRIVAL_THRESHOLD
)


def quaternion_to_yaw(w, x, y, z):
    """将四元数转换为偏航角 (Yaw, 单位: 度)"""
    return np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def normalize_angle_deg(angle):
    """将角度归一化到 [-180, 180]"""
    return (angle + 180.0) % 360.0 - 180.0


def compute_navigation(current_pos, end_pos, current_yaw_deg):
    """
    计算当前位置到终点的导航信息

    Returns:
        heading_error: 航向偏差 (度)
        distance_to_target: 水平距离 (米)
        height_error: 高度偏差 (米, NED: 正值表示需要下降)
    """
    dx, dy = end_pos[0] - current_pos[0], end_pos[1] - current_pos[1]
    heading_error = normalize_angle_deg(np.degrees(np.arctan2(dy, dx)) - current_yaw_deg)
    return heading_error, np.hypot(dx, dy), end_pos[2] - current_pos[2]


def _sleep_remaining(loop_start, dt):
    """剩余帧时间休眠，保持控制频率"""
    sleep_time = dt - (time.time() - loop_start)
    if sleep_time > 0:
        time.sleep(sleep_time)


def main():
    print("=" * 50)
    print("AirSim 深度图避障算法 — 全局目标点引导")
    print(f"起点: {START_POS} -> 终点: {END_POS}")
    print("=" * 50)

    # 初始化组件
    client = AirSimDepthClient(ip=AIRSIM_IP, port=AIRSIM_PORT, vehicle_name=VEHICLE_NAME)
    preprocessor = DepthPreprocessor()
    controller = ReactiveAvoidanceController()

    # 连接 AirSim
    if not client.connect():
        print("无法连接到 AirSim，请确保 UE4/UE5 仿真环境正在运行")
        sys.exit(1)

    # 直接瞬移到任务起点（目标高度），并自动对准终点方向
    print("\n正在重置并瞬移到任务起点...")
    client.reset_simulation()
    time.sleep(0.3)

    target_alt = -END_POS[2]
    start_yaw = np.degrees(np.arctan2(END_POS[1] - START_POS[1], END_POS[0] - START_POS[0]))
    ready_pos = (START_POS[0], START_POS[1], -target_alt)

    if not client.teleport_to_pose(ready_pos, yaw_deg=start_yaw):
        print("就位失败，程序退出")
        client.disconnect()
        sys.exit(1)
    time.sleep(0.5)
    print("已就位，开始避障飞行...\n")

    controller.reset()
    dt = 1.0 / CONTROL_RATE
    running = True
    mission_failed = False
    frame_count = 0
    consecutive_failures = 0
    start_time = time.time()
    frame_time_avg = dt
    stuck_counter = 0
    last_pos = None
    brake_logged = False
    in_end_zone = False

    STUCK_FRAME_THRESHOLD = int(CONTROL_RATE * 3)

    print(f"目标终点: {END_POS} | 到达阈值: {ARRIVAL_THRESHOLD}m")
    print("按 'q' 可提前退出\n")

    try:
        while running:
            loop_start = time.time()

            # ---- 1. 获取当前位姿 ----
            odom = client.get_odometry()
            if odom is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"[Failsafe] 连续失败 {consecutive_failures} 次，执行悬停保护")
                    client.send_velocity_command(0, 0, 0, 0, 0.5)
                if consecutive_failures >= EMERGENCY_LAND_FAILURES:
                    print("[Failsafe] 连续失败次数过多，执行紧急降落")
                    client.land()
                    running = False
                time.sleep(dt)
                continue

            current_pos = odom['position']
            current_yaw_deg = quaternion_to_yaw(*odom['orientation'])
            current_alt = -current_pos[2]  # NED -> 离地高度

            # ---- 卡死检测 (终点附近跳过) ----
            dist_to_end = np.hypot(current_pos[0] - END_POS[0], current_pos[1] - END_POS[1])
            if last_pos is not None and dist_to_end > ARRIVAL_THRESHOLD * 5:
                if np.hypot(current_pos[0] - last_pos[0], current_pos[1] - last_pos[1]) < 0.05:
                    stuck_counter += 1
                    if stuck_counter >= STUCK_FRAME_THRESHOLD:
                        print(f"\n[STUCK] 无人机卡死 {stuck_counter/CONTROL_RATE:.1f}s，执行紧急重置...")
                        client.emergency_reset()
                        controller.reset()
                        stuck_counter = 0
                        print("[STUCK] 重置完成\n")
                        continue
                else:
                    stuck_counter = 0
            last_pos = current_pos[:2]

            # ---- 2. 碰撞检测 ----
            collision = client.check_collision()
            if collision['has_collided']:
                print(f"\n[失败] 碰撞物体: {collision.get('object_name', 'Unknown')}")
                print("[失败] 检测到碰撞，任务判定为失败！")
                running = False
                mission_failed = True
                continue

            # ---- 4. 检查是否到达终点 ----
            heading_error, distance_to_target, _ = compute_navigation(current_pos, END_POS, current_yaw_deg)
            current_vel = odom.get('velocity', (0, 0, 0))
            speed = np.sqrt(sum(v**2 for v in current_vel))

            if distance_to_target < ARRIVAL_THRESHOLD:
                in_end_zone = True

            if in_end_zone:
                if speed < 0.5 and distance_to_target < ARRIVAL_THRESHOLD:
                    print(f"\n[成功] 已到达终点 (距离: {distance_to_target:.2f}m, 速度: {speed:.2f}m/s)")
                    running = False
                    continue

                if not brake_logged:
                    print(f"[刹车] 进入终点区域，正在精确就位...")
                    brake_logged = True

                # 计算到终点的世界坐标系误差，并转换到机体坐标系
                dx = END_POS[0] - current_pos[0]
                dy = END_POS[1] - current_pos[1]
                yaw_rad = np.deg2rad(current_yaw_deg)
                vx_body = dx * np.cos(yaw_rad) + dy * np.sin(yaw_rad)
                vy_body = -dx * np.sin(yaw_rad) + dy * np.cos(yaw_rad)

                # P 控制精确到位，限制最大速度避免冲过头
                cmd_vx = np.clip(vx_body * 0.8, -3.0, 3.0)
                cmd_vy = np.clip(vy_body * 0.8, -3.0, 3.0)
                cmd_yaw = np.clip(heading_error * 0.5, -15.0, 15.0)

                client.send_velocity_command(cmd_vx, cmd_vy, 0, cmd_yaw, dt * 2)
                frame_count += 1
                _sleep_remaining(loop_start, dt)
                continue

            # ---- 5. 获取深度图 ----
            raw_depth = client.get_depth_image(camera_name=DEPTH_CAMERA_NAME, image_type=IMAGE_TYPE_DEPTH)
            if raw_depth is None:
                consecutive_failures += 1
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    print(f"[Failsafe] 连续深度获取失败 {consecutive_failures} 次，执行悬停保护")
                    client.send_velocity_command(0, 0, 0, 0, 0.5)
                time.sleep(dt)
                continue
            consecutive_failures = 0

            # ---- 6. 预处理 (降采样 + 水平/垂直扇区分析) ----
            depth_resized = preprocessor.resize_depth(raw_depth, DEPTH_WIDTH, DEPTH_HEIGHT)
            sector_means, sector_mins = preprocessor.sector_depths(depth_resized, num_sectors=5)
            v_sector_means, v_sector_mins = preprocessor.vertical_sector_depths(depth_resized, num_v_sectors=3)

            # ---- 7. 避障决策 (3D + 目标引导 + 内嵌高度跟踪) ----
            control = controller.compute_control(
                sector_means, sector_mins,
                v_sector_means, v_sector_mins,
                current_altitude=current_alt,
                target_altitude=target_alt,
                heading_error=heading_error,
                distance_to_target=distance_to_target
            )

            # ---- 8. 发送控制指令 ----
            vx, yaw_rate, vz = control['forward_speed'], control['yaw_rate'], control['vertical_speed']

            actual_elapsed = time.time() - loop_start
            frame_time_avg = 0.9 * frame_time_avg + 0.1 * actual_elapsed
            cmd_duration = max(dt, frame_time_avg * 1.5)
            client.send_velocity_command(vx=vx, vy=0.0, vz=vz, yaw_rate=yaw_rate, duration=cmd_duration)

            # ---- 9. 可视化与调试 ----
            if DEBUG and frame_count % 5 == 0:
                fps = frame_count / (time.time() - start_time)
                v_str = f"Vz: {vz:5.2f}" if abs(vz) > 0.01 else "Vz: 0.00"
                pos_str = f"Pos: ({current_pos[0]:.1f}, {current_pos[1]:.1f}, {current_pos[2]:.1f})"
                print(f"[F{frame_count:04d}] {pos_str} | Status: {control['status']:12s} | "
                      f"Vx: {vx:5.2f} | Yaw: {yaw_rate:6.2f} | {v_str} | "
                      f"Alt: {current_alt:5.1f} | Dist: {distance_to_target:6.1f}m | FPS: {fps:.1f}")

            if SHOW_DEPTH_VIS:
                color_depth = preprocessor.create_colormap_depth(depth_resized, max_depth=50.0)
                overlay = preprocessor.draw_sector_overlay(
                    color_depth, sector_means,
                    controller.safe_distance, controller.critical_distance,
                    v_sector_means=v_sector_means,
                    v_safe_dist=controller.height_safe_distance,
                    v_critical_dist=controller.height_critical_distance
                )
                info_text = (f"Status: {control['status']} | Vx: {vx:.1f} | "
                            f"Yaw: {yaw_rate:.1f} | Vz: {vz:.1f} | Dist: {distance_to_target:.1f}m")
                cv2.putText(overlay, info_text, (10, DEPTH_HEIGHT - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("Depth Avoidance 3D", overlay)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    running = False

            # ---- 10. 频率控制 ----
            frame_count += 1
            _sleep_remaining(loop_start, dt)

    except KeyboardInterrupt:
        print("\n用户中断")
        mission_failed = True
    except Exception as e:
        print(f"\n运行时异常: {e}")
        mission_failed = True
    finally:
        print("\n正在停止无人机...")
        try:
            client.send_velocity_command(0, 0, 0, 0, 0.1)
            time.sleep(0.5)
            if not client.land():
                print("[Warn] 降落指令未完成，可能已在空中坠落")
        except Exception as e:
            print(f"[Warn] 停止/降落过程出错: {e}")
        try:
            client.disconnect()
        except Exception:
            pass
        cv2.destroyAllWindows()

        result = "失败 (碰撞/异常)" if mission_failed else "成功 (安全到达终点且速度为0)"
        print(f"\n{'=' * 50}\n任务结果: {result}\n{'=' * 50}\n程序已退出")


if __name__ == "__main__":
    main()
