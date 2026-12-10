import numpy as np

class Game:
    def __init__(self, alpha, mu=None, lam=0.0, x_star=0.0, y_star=0.0):
        self.alpha = alpha
        self.mu = (1 - alpha) if mu is None else mu
        self.x_star = x_star
        self.y_star = y_star
        self.lam = lam

    def grad_x(self, x, y):

        return self.alpha*(y - self.y_star) - self.mu*(x - self.x_star) - self.lam * x

    def grad_y(self, x, y):

        return self.mu*(y - self.y_star) + self.alpha*(x - self.x_star) + self.lam * y

    def exploitability(self, y):
        if self.mu <= 0:
            return float("inf")          # pure rotation: the best attack is unbounded
        else : return  (self.mu**2 + self.alpha**2)/(2*self.mu)*(y-self.y_star)**2


def run(game, x0, y0, eta, steps, method="gd"):
        x, y = x0, y0
        gx_prev, gy_prev = game.grad_x(x, y), game.grad_y(x, y)
        path = [(x,y)]

        for _ in range(steps):
            gx, gy = game.grad_x(x, y), game.grad_y(x, y)
            if method == "gd":
                x = x + eta * gx
                y = y - eta * gy


            elif method == "eg":
                xh, yh = x + eta * gx, y - eta * gy
                gx, gy = game.grad_x(xh, yh), game.grad_y(xh, yh)
                x = x + eta * gx
                y = y - eta * gy

            elif method == "ogd":
                x = x + eta * (2 * gx - gx_prev)
                y = y - eta * (2 * gy - gy_prev)
                gx_prev, gy_prev = gx, gy

            path.append((x, y))
        return np.array(path)




if __name__ == "__main__":
        g = Game(0.9)
        print(g.grad_x(0, 0), g.grad_y(0, 0))    # equilibrium: should print 0.0 0.0
        print(g.grad_x(1, 0), g.grad_y(1, 0))    # off equilibrium: nonzero

        p = run(Game(0.5), 1.0, 0.0, 0.1, 200)
        print(p[-1])                       # last position: should be close to (0, 0)
        q = run(Game(1.0), 1.0, 0.0, 0.1, 200)
        print(q[-1])     # pure rotation: should be FARTHER than 1 from (0, 0)

        g = Game(0.5)
        print(g.exploitability(0.0))   # should be 0.0
        print(g.exploitability(1.0))   # by hand: (0.25 + 0.25) / (2 * 0.5) * 1 = 0.5