import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Parametry
alpha_range = np.linspace(-10, 10, 100)
beta_range = np.linspace(-10, 10, 100)
Alpha, Beta = np.meshgrid(alpha_range, beta_range)


# 1. FUNKCJA WAGOWA μ(α,β) - LOSOWE WARTOŚCI
def mu_function_random(alpha, beta):
    # Tworzymy losową macierz o tym samym kształcie co alpha
    random_values = np.random.uniform(0, 1, alpha.shape)

    # Dodajemy pewną strukturę przestrzenną (opcjonalnie)
    spatial_structure = np.exp(-(alpha ** 2 + beta ** 2) / 50)
    random_values = random_values * spatial_structure

    return random_values


# Generujemy losową funkcję wagową
mu_values = mu_function_random(Alpha, Beta)

# 2. DZIEDZINA TRÓJKĄTA PREISACHA (β ≤ α)
triangle_domain = np.zeros_like(Alpha)
triangle_domain[Beta <= Alpha] = 1  # Warunek β ≤ α

# Mnożymy przez dziedzinę - tylko obszar β ≤ α ma niezerowe wartości
mu_values_domain = mu_values * triangle_domain

# WYKRES 3D - funkcja wagowa μ(α,β) z losowymi wartościami
fig = plt.figure(figsize=(16, 6))

# Wykres 3D
ax1 = fig.add_subplot(121, projection='3d')
surf = ax1.plot_surface(Alpha, Beta, mu_values_domain,
                        cmap='plasma', alpha=0.8, linewidth=0)
ax1.set_xlabel('α (górny próg)')
ax1.set_ylabel('β (dolny próg)')
ax1.set_zlabel('μ(α,β)')
ax1.set_title('Losowa funkcja wagowa μ(α,β)\nw modelu Preisacha (3D)')
fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=20)

# WYKRES 2D - dziedzina trójkąta Preisacha z losowymi wartościami
ax2 = fig.add_subplot(122)
# Pokazujemy tylko obszar gdzie β ≤ α
masked_mu = np.ma.masked_where(Beta > Alpha, mu_values)
contour = ax2.contourf(Alpha, Beta, masked_mu, levels=20, cmap='plasma')
ax2.plot(alpha_range, alpha_range, 'r-', linewidth=2, label='β = α (granica)')
ax2.set_xlabel('α (górny próg)')
ax2.set_ylabel('β (dolny próg)')
ax2.set_title('Losowa funkcja wagowa w dziedzinie\nPreisacha (2D - β ≤ α)')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')
fig.colorbar(contour, ax=ax2, shrink=0.8, aspect=20)

plt.tight_layout()
plt.show()