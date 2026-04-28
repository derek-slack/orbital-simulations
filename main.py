import numpy

from OrbitalMath import Orbits
from Planets import Body
import numpy as np
import matplotlib
matplotlib.use('Qt5agg')
import matplotlib.pyplot as plt

numpy.set_printoptions(legacy='1.25')
if __name__ == '__main__':
    AU = 1.496e11

    r_earth = 6378.1e3
    r_moon = 1737.4e3
    r_sun = 1
    v_earth = 29.8e3
    theta = -2.05*np.pi/3
    V_sat = 7.8e3
    r_sat = (300e3+r_earth)

    o_moon = 363300e3

    Sun = Body('Sun',1.9891e30,r_sun,np.array([[0,0],[0,0]]),'yo')
    Earth = Body('Earth',5.97219e24,r_earth,np.array([[AU,0],[0,v_earth]]),'bo')
    Moon = Body('Moon',7.34767e22,1737.4e3,np.array([[o_moon+AU,0],[0,1.08e3+v_earth]]),'go')
    Satellite = Body('LEO',420e3,1,np.array([[r_sat*np.cos(theta)+AU,-r_sat*np.sin(theta)],[V_sat*np.sin(theta),V_sat*np.cos(theta)+v_earth]]),'ro')

    aT = (r_sat + o_moon)/2

    V1 = np.sqrt(Earth.mu*(2/r_sat - 1/aT))
    dV1 = V1 - V_sat

    VT_a = np.sqrt(Earth.mu*(2/o_moon-1/aT))
    V2 = np.sqrt(Earth.mu*(1/o_moon))

    dV2 = V2 - VT_a

    angle_delta_V = -1*np.pi/3
    T1 = {'Name':'LEO','Maneuver':'delta_V','Result':3.13e3,'Location':-np.pi/4,'Reference_Frame':'Earth','Check':'angle'}
    T2 = {'Name':'LEO','Maneuver':'delta_V','Result':0.8e3,'Location':-np.pi,'Reference_Frame':'Earth','Check':'true_anomaly'}
    T3 = {'Name': 'LEO', 'Maneuver': 'delta_V', 'Result': -dV2/5, 'Location': -np.pi / 1.5, 'Reference_Frame': 'Earth',
          'Check': 'true_anomaly'}
    Trajectory_dict_list = [T1,T2]
    Satellite.add_Trajectory(Trajectory_dict_list)
    Bodys = [Sun,Earth,Moon,Satellite]

    Sys = Orbits(Bodys)

    Sys.r_earth = r_earth
    Sys.r_moon = r_moon

    Sys.dt_min = 1e-3
    Sys.dt_max = 1e5
    Sys.e_max = 1e-3


    t = [0,24*3600*200]

    t_all, x_all = Sys.run_sim(t,50)


    pos = np.zeros([len(Bodys) * 2, len(t_all)])
    vel = np.zeros([len(Bodys) * 2, len(t_all)])

    for t_idx in range(len(t_all)):
        state = x_all[t_idx]
        for i in range(len(Bodys)):

            pos[i * 2: i * 2 + 2, t_idx] = state[i * 2]
            vel[i * 2: i * 2 + 2, t_idx] = state[i * 2 + 1]
    xs = pos/AU

    # Sys.plot(Bodys, pos, pos[2:4, :], [-363300e3, 363300e3], [-363300e3, 363300e3],'')
    Sys.plot_animate(Bodys, pos, pos[2:4, :], [-363300e3*2, 363300e3*2], [-363300e3*2, 363300e3*2],'')
    h = 1
    h=1
