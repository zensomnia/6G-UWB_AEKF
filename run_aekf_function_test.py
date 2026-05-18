import numpy as np
import matplotlib.pyplot as plt


from sensor_uwb import Vehicle, UWB

from sensor_6g import SixGSensor

from aekf_fusion import AEKF_Fusion, select_uwb_anchors

def main():

    dt = 0.1
    steps = 400
    

    leader = Vehicle(start_pos=[10, 0], velocity=10, name="Leader")

    follower = Vehicle(start_pos=[0, 0], velocity=10, name="Follower")

    sensor_6g = SixGSensor()
    sensor_uwb = UWB(std_dev=0.1)
    

    follower_anchors_local = {
        'A':[ 2.25,  0.9],
        'B': [ 2.25, -0.9],
        'C': [-2.25, -0.9],
        'D':[-2.25,  0.9]
    }
    

    ekf = AEKF_Fusion(dt=dt, sigma_a=1.0, x0=[10.0, 0.0, 10.0, 0.0])

    history_true = []
    history_6g_raw = []
    history_aekf =[]
    history_nlos_flag = []
    history_alpha =[]

    print("Start Simulation...")

    for k in range(steps):

        turn_rate = 0.05 if k > 100 else 0.0
        pos_l_true = leader.move(dt, turn_rate=turn_rate)[0:2]
        pos_f_true = follower.move(dt, turn_rate=turn_rate)[0:2]
        

        z_6g, is_nlos = sensor_6g.read(pos_l_true)
        

        active_anchor_keys = select_uwb_anchors(
            ego_pos=pos_f_true, 
            ego_heading=follower.state[3], 
            target_pos=pos_l_true, 
            anchors=follower_anchors_local
        )
        
        uwb_measurements =[]
        for key in active_anchor_keys:
            anchor_global_pos = follower.get_sensor_global_pos(follower_anchors_local[key])
            dist = sensor_uwb.range(anchor_global_pos, pos_l_true)
            uwb_measurements.append((dist, anchor_global_pos))

        x_est = ekf.step(z_6g=z_6g, uwb_measurements=uwb_measurements)
        

        history_true.append(pos_l_true)
        history_6g_raw.append(z_6g)
        history_aekf.append(x_est[0:2])
        history_nlos_flag.append(is_nlos)
        history_alpha.append(ekf.last_alpha)


    arr_true = np.array(history_true)
    arr_6g = np.array(history_6g_raw)
    arr_aekf = np.array(history_aekf)
    arr_flags = np.array(history_nlos_flag)
    arr_alpha = np.array(history_alpha)
    
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(arr_true[:, 0], arr_true[:, 1], 'k-', linewidth=2, label="Ground Truth (Target)")

    los_idx = ~arr_flags
    nlos_idx = arr_flags
    plt.scatter(arr_6g[los_idx, 0], arr_6g[los_idx, 1], c='g', s=10, alpha=0.3, label="6G LOS")
    plt.scatter(arr_6g[nlos_idx, 0], arr_6g[nlos_idx, 1], c='r', s=10, alpha=0.5, label="6G NLOS (Outliers)")

    plt.plot(arr_aekf[:, 0], arr_aekf[:, 1], 'b-', linewidth=2.5, label="AEKF Fusion Output")
    
    plt.title("Trajectory Tracking: AEKF vs 6G Raw")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.legend()
    plt.grid(True)
    plt.axis('equal')
    

    plt.subplot(1, 2, 2)
    time_axis = np.arange(steps) * dt
    plt.plot(time_axis, arr_alpha, 'm-', linewidth=2, label=r'Inflation Factor $\alpha$')
    

    for i in range(steps):
        if arr_flags[i]:
            plt.axvspan(i*dt, (i+1)*dt, color='red', alpha=0.1)
            
    plt.title("AEKF Adaptive Mechanism: Inflation Factor over Time")
    plt.xlabel("Time (s)")
    plt.ylabel(r"$\alpha$ Value (Trust Level modifier)")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()