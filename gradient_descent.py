import numpy as np
import matlplotlib.pyplot as plt


class gradient_descent():

    def __init__(self, learning_rate = 0.01, number_of_iterations = 1000, initial_value = 10):
        self.learning_rate = learning_rate
        self.number_of_iterations = number_of_iterations
        self.initial_value = initial_value
        self.history = []

    def cost_function(self, x):
        return x ** 2

    def gradient_descent(self):
        x = self.initial_value
        self.history = [x] # stores the history of the gradient descent

        for i in range(self.number_of_iterations):
            grad = self.gradient(x)
            x = x - self.learning_rate * grad
            self.history.append(x)

        return x, self.history

    def visualize_2d(self):
        final_x, history = self.gradient_descent()

        x_values = np.linspace(-15, 15, 300)
        y_values = [self.cost_function(x) for x in x_values]

        plt.figure(figsize=(10, 6))
        plt.plot(x_values, y_values, 'b-', label = 'f(x) = x2')

        history_y = [self.cost_function(x) for x in history]
        plt.plot(history, history_y, 'ro-', markersize=4, label='Gradient Descent Path')
        
        # Mark start and end
        plt.plot(history[0], history_y[0], 'go', markersize=10, label='Start')
        plt.plot(history[-1], history_y[-1], 'r*', markersize=15, label='Minimum')
        
        plt.xlabel('x')
        plt.ylabel('f(x)')
        plt.title(f'Gradient Descent (LR={self.learning_rate})')
        plt.legend()
        plt.grid(True)
        plt.show()

    def compare_learning_rates(self, rates=[0.01, 0.1, 0.5]):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        for idx, lr in enumerate(rates):
            # Temporarily change learning rate
            original_lr = self.learning_rate
            self.learning_rate = lr
            
            # Run gradient descent
            final_x, history = self.run_gradient_descent()
            
            # Plot
            x_vals = np.linspace(-15, 15, 300)
            y_vals = [self.cost_function(x) for x in x_vals]
            
            axes[idx].plot(x_vals, y_vals, 'b-', alpha=0.3)
            history_y = [self.cost_function(x) for x in history]
            axes[idx].plot(history, history_y, 'ro-', markersize=3)
            axes[idx].set_title(f'LR = {lr}')
            axes[idx].set_xlabel('x')
            axes[idx].set_ylabel('f(x)')
            axes[idx].grid(True)
            
            # Restore original
            self.learning_rate = original_lr
        
        plt.tight_layout()
        plt.show()

    def apply_to_regression(self, X, y):
        theta_0 = 0
        theta_1 = 0
        m = len(X) #Length of input data
        history_theta_0 = []
        history_theta_1 = []
        cost_history = []

        for i in range(self.number_of_iterations):
            predictions = theta_0 + theta_1 * X

            cost = np.sum((predictions-y) **2 ) / (2 *m)
            cost_history.append(cost)

            grad_theta0 = np.sum(predictions-y) / m
            grad_theta1 = np.sum((predictions-y) * X) / m

            # Update parameters
            theta0 = theta0 - self.learning_rate * grad_theta0
            theta1 = theta1 - self.learning_rate * grad_theta1
            
            history_theta_0.append(theta0)
            history_theta_1.append(theta1)
        
        return theta0, theta1, cost_history # Optional return can include history_theta_0 and history_theta_1
