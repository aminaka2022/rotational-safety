import numpy as np

class Game:
    def __init__(self, alpha, mu=None, x_star=0.0, y_star=0.0):
        self.alpha = alpha
        self.mu = (1 - alpha) if mu is None else mu
        self.x_star = x_star
        self.y_star = y_star

    def grad_x(self, x, y):

        return self.alpha*(y - self.y_star) - self.mu*(x - self.x_star)

    def grad_y(self, x, y):

        return self.mu*(y - self.y_star) + self.alpha*(x - self.x_star)


def run(game, x0, y0, eta, steps):
        x, y = x0, y0
        path = [(x,y)]
        for _ in range(steps):
            gx = game.grad_x(x, y)
            gy = game.grad_y(x, y)
            x = x + eta * gx
            y = y - eta * gy

            path.append((x, y))
        return np.array(path)




if __name__ == "__main__":                   # like: public static void main
        g = Game(0.9)
        print(g.grad_x(0, 0), g.grad_y(0, 0))    # equilibrium: should print 0.0 0.0
        print(g.grad_x(1, 0), g.grad_y(1, 0))    # off equilibrium: nonzero

        p = run(Game(0.5), 1.0, 0.0, 0.1, 200)
        print(p[-1])                       # last position: should be close to (0, 0)
        q = run(Game(1.0), 1.0, 0.0, 0.1, 200)
        print(q[-1])                       # pure rotation: should be FARTHER than 1 from (0, 0)