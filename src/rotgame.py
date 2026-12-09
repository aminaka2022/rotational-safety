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

if __name__ == "__main__":                   # like: public static void main
        g = Game(0.9)
        print(g.grad_x(0, 0), g.grad_y(0, 0))    # equilibrium: should print 0.0 0.0
        print(g.grad_x(1, 0), g.grad_y(1, 0))    # off equilibrium: nonzero