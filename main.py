import numpy

from OrbitalMath import Orbits
from Planets import Body
import numpy as np
import matplotlib
matplotlib.use('Qtagg')
import matplotlib.pyplot as plt

numpy.set_printoptions(legacy='1.25')
if __name__ == '__main__':
    AU = 1.496e11
    r_earth = 6378.1e3
    r_sun = 1
    v_earth = 29.8e3
    # Sun = Body('Sun',1.9891e30,r_sun,np.array([[0,0],[0,0]]))
    Earth = Body('Earth',5.97219e24,r_earth,np.array([[0,0],[0,0]]))
    Moon = Body('Moon',7.34767e22,1737.4e3,np.array([[363300e3,0],[0,1.08e3]]))
    Satellite = Body('LEO',420e3,1,np.array([[400e3+r_earth,0],[0,7.8e3]]))
    Sys = Orbits([Earth, Moon, Satellite])
    t = [0,3600*24]
    dt = t[1]/1000
    t_all, x_all = Sys.run_sim(t, dt)
    xs = x_all/AU

    # Transform to Earth-centered frame

    # earth_pos = xs[2:4,:]
    # moon_pos_relative = xs[4:6,:] - earth_pos  # Moon position relative to Earth
    #
    # plt.plot(moon_pos_relative[0], moon_pos_relative[1], 'o')
    # plt.show()

    plt.plot(x_all[2,:],x_all[3,:],label='Moon')
    plt.plot(x_all[0,:],x_all[1,:],'bo','MarkerSize',5,label='Earth')
    plt.plot(x_all[4, :] , x_all[5, :] ,label='LEO')
    # plt.plot(x_all[6, :] / AU, x_all[7, :] / AU, label='LEO')
    plt.legend( numpoints = 1 )
    # plt.xlim([-1.5,1.5])
    # plt.ylim([-1.5, 1.5])
    plt.show()
    h=1