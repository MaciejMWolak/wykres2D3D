import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class EverettIntegral:
    def __init__(self, alpha_range=(-10, 10), beta_range=(-10, 10), h_alpha=0.5, h_beta=0.5):
        """
        Inicjalizacja całki Everetta

        Parameters:
        alpha_range, beta_range: zakresy zmiennych
        h_alpha, h_beta: kroki dyskretyzacji
        """
        self.alpha_range = alpha_range
        self.beta_range = beta_range
        self.h_alpha = h_alpha
        self.h_beta = h_beta

        # Tworzenie siatki
        self.create_grid()

    def create_grid(self):
        """Tworzy dwuwymiarową siatkę punktów w obrębie trójkąta β ≤ α"""
        alpha_min, alpha_max = self.alpha_range
        beta_min, beta_max = self.beta_range

        # Punkty siatki
        self.alpha_points = np.arange(alpha_min, alpha_max + self.h_alpha, self.h_alpha)
        self.beta_points = np.arange(beta_min, beta_max + self.h_beta, self.h_beta)

        # Macierz 2D
        self.Alpha, self.Beta = np.meshgrid(self.alpha_points, self.beta_points)

        # Maska dla trójkąta Preisacha (β ≤ α)
        self.triangle_mask = self.Beta <= self.Alpha

    def density_function(self, alpha, beta, function_type='gaussian'):
        """
        Funkcja gęstości μ(α, β)

        Parameters:
        function_type: 'gaussian', 'uniform', 'linear'
        """
        if function_type == 'gaussian':
            # Funkcja Gaussa 2D
            return np.exp(-(alpha ** 2 + beta ** 2) / 25)
        elif function_type == 'uniform':
            # Rozkład jednostajny
            return np.ones_like(alpha) * 0.5
        elif function_type == 'linear':
            # Funkcja liniowa
            return (alpha + 10) / 20 * (beta + 10) / 20
        else:
            raise ValueError("Nieznany typ funkcji")

    def hysteronswitch_function(self, alpha, beta, x_t, history=None):
        """
        Funkcja przełączająca γα,β[x(t)] o wartościach ±1

        Parameters:
        alpha, beta: próg histeronu
        x_t: aktualna wartość sygnału wejściowego
        history: historia stanów (dla zaawansowanej implementacji)
        """
        # Prosta implementacja histeronu
        if history is None:
            # Dla uproszczenia - histeron bez pamięci
            if x_t >= alpha:
                return 1
            elif x_t <= beta:
                return -1
            else:
                return 0  # Stan pośredni
        else:
            # Implementacja z pamięcią (można rozbudować)
            return self.hysteronswitch_function(alpha, beta, x_t)

    def compute_everett_integral(self, x_t, density_type='gaussian'):
        """
        Oblicza całkę Everetta dla danego x(t)

        y(t) = h_α * h_β * Σ μij * γαi,βj[x(t)]
        """
        # 1. Oblicz wartości funkcji gęstości
        mu_values = self.density_function(self.Alpha, self.Beta, density_type)

        # 2. Określ stany histeronów
        gamma_values = np.zeros_like(self.Alpha)
        for i in range(self.Alpha.shape[0]):
            for j in range(self.Alpha.shape[1]):
                if self.triangle_mask[i, j]:  # Tylko w dziedzinie β ≤ α
                    gamma_values[i, j] = self.hysteronswitch_function(
                        self.Alpha[i, j], self.Beta[i, j], x_t
                    )

        # 3. Oblicz sumę ważoną
        weighted_sum = np.sum(mu_values * gamma_values * self.triangle_mask)

        # 4. Pomnóż przez kroki dyskretyzacji
        y_t = self.h_alpha * self.h_beta * weighted_sum

        return y_t, mu_values, gamma_values

    def visualize_results(self, x_values, y_values, mu_values, gamma_values, x_current=None):
        """Wizualizacja wyników"""
        fig = plt.figure(figsize=(16, 10))

        # 1. Wykres funkcji gęstości μ(α, β)
        ax1 = fig.add_subplot(231)
        masked_mu = np.ma.masked_where(~self.triangle_mask, mu_values)
        contour1 = ax1.contourf(self.Alpha, self.Beta, masked_mu, levels=20, cmap='viridis')
        ax1.plot(self.alpha_points, self.alpha_points, 'r-', linewidth=2, label='β = α')
        ax1.set_xlabel('α')
        ax1.set_ylabel('β')
        ax1.set_title('Funkcja gęstości μ(α, β)')
        ax1.legend()
        ax1.set_aspect('equal')
        plt.colorbar(contour1, ax=ax1)

        # 2. Wykres stanów histeronów dla aktualnego x(t)
        ax2 = fig.add_subplot(232)
        if x_current is not None:
            current_gamma = np.zeros_like(self.Alpha)
            for i in range(self.Alpha.shape[0]):
                for j in range(self.Alpha.shape[1]):
                    if self.triangle_mask[i, j]:
                        current_gamma[i, j] = self.hysteronswitch_function(
                            self.Alpha[i, j], self.Beta[i, j], x_current
                        )

            masked_gamma = np.ma.masked_where(~self.triangle_mask, current_gamma)
            contour2 = ax2.contourf(self.Alpha, self.Beta, masked_gamma, levels=20, cmap='RdBu_r')
            ax2.plot(self.alpha_points, self.alpha_points, 'k-', linewidth=2)
            ax2.set_xlabel('α')
            ax2.set_ylabel('β')
            ax2.set_title(f'Stany histeronów γα,β[x(t)] dla x(t) = {x_current:.2f}')
            ax2.set_aspect('equal')
            plt.colorbar(contour2, ax=ax2)

        # 3. Wykres odpowiedzi y(x)
        ax3 = fig.add_subplot(233)
        ax3.plot(x_values, y_values, 'b-', linewidth=2)
        if x_current is not None:
            current_y = self.compute_everett_integral(x_current)[0]
            ax3.plot(x_current, current_y, 'ro', markersize=8, label=f'x(t) = {x_current:.2f}')
            ax3.legend()
        ax3.set_xlabel('Sygnał wejściowy x(t)')
        ax3.set_ylabel('Odpowiedź y(t)')
        ax3.set_title('Charakterystyka y(x) - całka Everetta')
        ax3.grid(True, alpha=0.3)

        # 4. Wykres 3D funkcji gęstości
        ax4 = fig.add_subplot(234, projection='3d')
        surf = ax4.plot_surface(self.Alpha, self.Beta, mu_values * self.triangle_mask,
                                cmap='viridis', alpha=0.8)
        ax4.set_xlabel('α')
        ax4.set_ylabel('β')
        ax4.set_zlabel('μ(α, β)')
        ax4.set_title('Funkcja gęstości 3D')

        # 5. Mapa gęstości histeronów
        ax5 = fig.add_subplot(235)
        active_hysterons = np.sum((gamma_values != 0) & self.triangle_mask)
        total_hysterons = np.sum(self.triangle_mask)
        density_map = (gamma_values != 0) & self.triangle_mask

        im = ax5.imshow(density_map.astype(float), extent=[self.alpha_points[0], self.alpha_points[-1],
                                                           self.beta_points[0], self.beta_points[-1]],
                        cmap='hot', origin='lower', aspect='auto')
        ax5.set_xlabel('α')
        ax5.set_ylabel('β')
        ax5.set_title(f'Aktywne histerony: {active_hysterons}/{total_hysterons}')
        plt.colorbar(im, ax=ax5)

        # 6. Informacje o obliczeniach
        ax6 = fig.add_subplot(236)
        ax6.axis('off')
        info_text = f"""
        PARAMETRY OBLICZEŃ:
        Zakres α: {self.alpha_range}
        Zakres β: {self.beta_range}
        Kroki: h_α={self.h_alpha}, h_β={self.h_beta}
        Punkty siatki: {len(self.alpha_points)}×{len(self.beta_points)}
        Histerony w dziedzinie: {total_hysterons}

        WYNIK:
        Zakres y(x): [{min(y_values):.3f}, {max(y_values):.3f}]
        Amplituda: {max(y_values) - min(y_values):.3f}
        """
        ax6.text(0.1, 0.9, info_text, transform=ax6.transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()
        plt.show()


# PRZYKŁAD UŻYCIA
def main():
    # 1. Inicjalizacja całki Everetta
    everett = EverettIntegral(alpha_range=(-8, 8), beta_range=(-8, 8), h_alpha=0.5, h_beta=0.5)

    # 2. Generowanie sygnału testowego
    x_test = np.linspace(-10, 10, 100)
    y_results = []

    print("Obliczanie całki Everetta...")
    for x in x_test:
        y_t, mu_vals, gamma_vals = everett.compute_everett_integral(x, 'gaussian')
        y_results.append(y_t)

    # 3. Obliczenie dla aktualnej wartości (przykładowo x=2.5)
    x_current = 2.5
    y_current, mu_current, gamma_current = everett.compute_everett_integral(x_current, 'gaussian')

    print(f"\nWynik dla x(t) = {x_current}: y(t) = {y_current:.6f}")

    # 4. Wizualizacja
    everett.visualize_results(x_test, y_results, mu_current, gamma_current, x_current)


# TEST RÓŻNYCH FUNKCJI GĘSTOŚCI
def test_density_functions():
    """Test różnych funkcji gęstości"""
    everett = EverettIntegral(alpha_range=(-5, 5), beta_range=(-5, 5), h_alpha=0.5, h_beta=0.5)
    x_test = np.linspace(-6, 6, 50)

    density_types = ['gaussian', 'uniform', 'linear']

    plt.figure(figsize=(15, 5))

    for i, density_type in enumerate(density_types):
        y_results = []
        for x in x_test:
            y_t, _, _ = everett.compute_everett_integral(x, density_type)
            y_results.append(y_t)

        plt.subplot(1, 3, i + 1)
        plt.plot(x_test, y_results, 'b-', linewidth=2)
        plt.xlabel('x(t)')
        plt.ylabel('y(t)')
        plt.title(f'Całka Everetta - {density_type} μ(α,β)')
        plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
    test_density_functions()