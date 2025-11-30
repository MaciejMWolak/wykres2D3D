import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Parametry
alpha_range = np.linspace(-10, 10, 100)
beta_range = np.linspace(-10, 10, 100)
Alpha, Beta = np.meshgrid(alpha_range, beta_range)

# 1. FUNKCJA WAGOWA μ(α,β) - przykład funkcji Gaussa 2D
def mu_function(alpha, beta):
    # Funkcja Gaussa 2D jako przykład funkcji gęstości
    return np.exp(-(alpha**2 + beta**2) / 25)

mu_values = mu_function(Alpha, Beta)

# 2. DZIEDZINA TRÓJKĄTA PREISACHA (β ≤ α)
triangle_domain = np.zeros_like(Alpha)
triangle_domain[Beta <= Alpha] = 1  # Warunek β ≤ α

# WYKRES 3D - funkcja wagowa μ(α,β)
fig = plt.figure(figsize=(15, 6))

# Wykres 3D
ax1 = fig.add_subplot(121, projection='3d')
surf = ax1.plot_surface(Alpha, Beta, mu_values * triangle_domain,
                       cmap='viridis', alpha=0.8)
ax1.set_xlabel('α (górny próg)')
ax1.set_ylabel('β (dolny próg)')
ax1.set_zlabel('μ(α,β)')
ax1.set_title('Funkcja wagowa μ(α,β) w modelu Preisacha\n(3D)')
fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=20)

# WYKRES 2D - dziedzina trójkąta Preisacha
ax2 = fig.add_subplot(122)
# Pokazujemy tylko obszar gdzie β ≤ α
masked_mu = np.ma.masked_where(Beta > Alpha, mu_values)
contour = ax2.contourf(Alpha, Beta, masked_mu, levels=20, cmap='plasma')
ax2.plot(alpha_range, alpha_range, 'r--', linewidth=2, label='β = α (granica)')
ax2.set_xlabel('α (górny próg)')
ax2.set_ylabel('β (dolny próg)')
ax2.set_title('Dziedzina trójkąta Preisacha\n(2D - β ≤ α)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')
fig.colorbar(contour, ax=ax2, shrink=0.8, aspect=20)

plt.tight_layout()
plt.show()

# DODATKOWY WYKRES - funkcja przełączająca γ (histeron)
plt.figure(figsize=(10, 6))

# Symulacja histeronu dla przykładowych wartości
x_input = np.linspace(-15, 15, 1000)
alpha_example = 2
beta_example = -2

# Prosta implementacja histeronu
gamma_values = []
current_state = -1
for x in x_input:
    if x >= alpha_example:
        current_state = 1
    elif x <= beta_example:
        current_state = -1
    gamma_values.append(current_state)

plt.plot(x_input, gamma_values, 'b-', linewidth=2)
plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
plt.axvline(x=alpha_example, color='r', linestyle='--', label=f'α = {alpha_example}')
plt.axvline(x=beta_example, color='g', linestyle='--', label=f'β = {beta_example}')
plt.xlabel('Sygnał wejściowy x(t)')
plt.ylabel('Stan histeronu γ')
plt.title('Funkcja przełączająca histeronu\n(przykład dla α=2, β=-2)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim(-1.5, 1.5)
plt.show()