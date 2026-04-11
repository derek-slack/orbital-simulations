import numpy as np
import matplotlib
matplotlib.use('Qtagg')
import matplotlib.pyplot as plt

class Orbits():
    def __init__(self,bodys):
        self.G = 6.673e-11 # m3.kg-1.s-2

        self.all_bodys = bodys

    def three_body(self, p1, x, px, p2):
        F = -self.G*(p1.m)*(p2.m)/(np.linalg.norm(x[0]-px[0])**2)
        F_vec = F*(x[0]-px[0])/np.linalg.norm(x[0]-px[0])
        return F_vec

    def net_a(self,p1, x, k):
        net_F = np.array([0.,0.])

        for i, planet in enumerate(self.all_bodys):
            if planet is not p1:
                f = self.three_body(p1, x[(k*2):(k*2)+2], x[(i*2):(i*2)+2], planet)
                print(f"Force on {p1.name} from {planet.name}: {f}")
                net_F += f
        return net_F/p1.m

    def solve_x_dot(self,x,T):
        x_dot = np.zeros(x.shape)
        for j in range(len(x_dot)):
            if j % 2 == 1:
                i = int((j-1)/2)
                x_dot[j] = self.net_a(self.all_bodys[i], x, i) + T / self.all_bodys[i].m
            else:
                x_dot[j] = x[j+1]
            # x_dot[1] = self.net_a(self.all_bodys[0],x,0) + T/ self.all_bodys[0].m
            # x_dot[2] = x[3]
            # x_dot[3] = self.net_a(self.all_bodys[1],x,1) + T / self.all_bodys[1].m
            # x_dot[4] = x[5]
            # x_dot[5] = self.net_a(self.all_bodys[2],x,2) + T / self.all_bodys[2].m
            # x_dot[6] = x[7]
            # x_dot[7] = self.net_a(self.all_bodys[3], x, 3) + T / self.all_bodys[3].m
        return x_dot

    def rk4(self,x,dt,T):
        k1 = dt*self.solve_x_dot(x,T)
        k2 = dt*self.solve_x_dot(x+0.5*k1, T)
        k3 = dt * self.solve_x_dot(x + 0.5 * k2, T)
        k4 = dt * self.solve_x_dot(x + k3, T)

        x_new = x + (1 / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        return x_new

    def run_sim(self,t, dt):
        n = int((t[1]-t[0])/dt)
        ts = np.linspace(t[0],t[1],n)
        x_all = np.zeros([int(len(self.all_bodys)*2),n])
        xs = np.zeros([int(len(self.all_bodys)*2),2])
        for i, ti in enumerate(ts):
            for j, planet in enumerate(self.all_bodys):
                xs[j*2:(j*2)+2,:] = planet.x
            x_new = self.rk4(xs,dt,0)
            for j, planet in enumerate(self.all_bodys):
                x_all[j * 2:(j * 2) + 2, i] = x_new[j*2, :]
                planet.x = x_new[j * 2:(j * 2) + 2]

        return ts, x_all





