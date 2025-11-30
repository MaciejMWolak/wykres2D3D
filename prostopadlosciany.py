import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Parametry
alpha_range = np.linspace(-10, 10, 100)
beta_range = np.linspace(-10, 10, 100)
Alpha, Beta = np.meshgrid(alpha_range, beta_range)


# 1. FUNKCJA WAGOWA μ(α,β) - LOSOWE WARTOŚCI
def mu_function_random(alpha, beta):
    random_values = np.random.uniform(0, 1, alpha.shape)
    spatial_structure = np.exp(-(alpha ** 2 + beta ** 2) / 50)
    random_values = random_values * spatial_structure
    return random_values


# Generujemy losową funkcję wagową
mu_values = mu_function_random(Alpha, Beta)

# 2. DZIEDZINA TRÓJKĄTA PREISACHA (β ≤ α)
triangle_domain = np.zeros_like(Alpha)
triangle_domain[Beta <= Alpha] = 1
mu_values_domain = mu_values * triangle_domain

# 3. GENERUJEMY LOSOWE PROSTOPADŁOŚCIANY
num_rectangles = 8  # Liczba prostopadłościanów
rectangles = []

# Obliczamy Δα i Δβ
delta_alpha = alpha_range[1] - alpha_range[0]
delta_beta = beta_range[1] - beta_range[0]

for i in range(num_rectangles):
    # Losujemy środek prostopadłościanu w dziedzinie β ≤ α
    while True:
        center_alpha = np.random.uniform(-8, 8)
        center_beta = np.random.uniform(-8, center_alpha)  # Zawsze β ≤ α
        if center_beta <= center_alpha:
            break

    # Losujemy rozmiary prostopadłościanu
    width_alpha = np.random.uniform(1, 3)
    width_beta = np.random.uniform(1, 3)

    # Wyznaczamy granice prostopadłościanu
    alpha_min = center_alpha - width_alpha / 2
    alpha_max = center_alpha + width_alpha / 2
    beta_min = center_beta - width_beta / 2
    beta_max = center_beta + width_beta / 2

    # Upewniamy się że prostopadłościan jest w dziedzinie
    alpha_min = max(alpha_min, -10)
    alpha_max = min(alpha_max, 10)
    beta_min = max(beta_min, -10)
    beta_max = min(beta_max, alpha_max)  # β_max ≤ α_max

    rectangles.append({
        'alpha_min': alpha_min, 'alpha_max': alpha_max,
        'beta_min': beta_min, 'beta_max': beta_max
    })

# 4. OBLICZAMY SUMĘ Δα×Δβ×μ(α,β) dla każdego prostopadłościanu
total_sum = 0
rectangle_sums = []

for i, rect in enumerate(rectangles):
    # Znajdujemy indeksy punktów siatki w obrębie prostopadłościanu
    alpha_mask = (Alpha >= rect['alpha_min']) & (Alpha <= rect['alpha_max'])
    beta_mask = (Beta >= rect['beta_min']) & (Beta <= rect['beta_max'])
    rect_mask = alpha_mask & beta_mask & (Beta <= Alpha)  # Tylko dziedzina β ≤ α

    # Obliczamy sumę dla tego prostopadłościanu
    rect_sum = np.sum(mu_values_domain[rect_mask]) * delta_alpha * delta_beta
    rectangle_sums.append(rect_sum)
    total_sum += rect_sum

    print(f"Prostopadłościan {i + 1}:")
    print(f"  α ∈ [{rect['alpha_min']:.2f}, {rect['alpha_max']:.2f}]")
    print(f"  β ∈ [{rect['beta_min']:.2f}, {rect['beta_max']:.2f}]")
    print(f"  Suma Δα×Δβ×μ(α,β) = {rect_sum:.6f}")

print(f"\nSUMA CAŁKOWITA wszystkich prostopadłościanów: {total_sum:.6f}")

# 5. WYKRESY
fig = plt.figure(figsize=(16, 6))

# Wykres 3D
ax1 = fig.add_subplot(121, projection='3d')
surf = ax1.plot_surface(Alpha, Beta, mu_values_domain, cmap='plasma', alpha=0.6, linewidth=0)

# Rysujemy prostopadłościany
colors = plt.cm.tab10(np.linspace(0, 1, num_rectangles))
for i, rect in enumerate(rectangles):
    # Wierzchołki prostopadłościanu
    alpha_corners = [rect['alpha_min'], rect['alpha_max']]
    beta_corners = [rect['beta_min'], rect['beta_max']]

    # Rysujemy krawędzie prostopadłościanu
    for a in alpha_corners:
        for b in beta_corners:
            if b <= a:  # Tylko w dziedzinie
                # Znajdujemy wartość μ w tym punkcie
                a_idx = np.argmin(np.abs(alpha_range - a))
                b_idx = np.argmin(np.abs(beta_range - b))
                mu_val = mu_values_domain[b_idx, a_idx]

                # Rysujemy pionową linię od zera do wartości funkcji
                ax1.plot([a, a], [b, b], [0, mu_val], color=colors[i], linewidth=2)

ax1.set_xlabel('α (górny próg)')
ax1.set_ylabel('β (dolny próg)')
ax1.set_zlabel('μ(α,β)')
ax1.set_title('Losowa funkcja wagowa z prostopadłościanami\n(3D)')
fig.colorbar(surf, ax=ax1, shrink=0.6, aspect=20)

# Wykres 2D
ax2 = fig.add_subplot(122)
masked_mu = np.ma.masked_where(Beta > Alpha, mu_values)
contour = ax2.contourf(Alpha, Beta, masked_mu, levels=20, cmap='plasma')

# Rysujemy prostokąty (rzuty prostopadłościanów)
for i, rect in enumerate(rectangles):
    rect_width = rect['alpha_max'] - rect['alpha_min']
    rect_height = rect['beta_max'] - rect['beta_min']
    rect_patch = plt.Rectangle(
        (rect['alpha_min'], rect['beta_min']), rect_width, rect_height,
        linewidth=2, edgecolor=colors[i], facecolor='none', label=f'Prost. {i + 1}'
    )
    ax2.add_patch(rect_patch)

    # Dodajemy wartość sumy
    ax2.text(rect['alpha_min'] + rect_width / 2, rect['beta_min'] + rect_height / 2,
             f'{rectangle_sums[i]:.3f}', ha='center', va='center',
             fontsize=8, color='white', weight='bold')

ax2.plot(alpha_range, alpha_range, 'r-', linewidth=2, label='β = α')
ax2.set_xlabel('α (górny próg)')
ax2.set_ylabel('β (dolny próg)')
ax2.set_title('Prostopadłościany w dziedzinie Preisacha\n(2D)')
ax2.legend(loc='upper left', fontsize=8)
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')
fig.colorbar(contour, ax=ax2, shrink=0.8, aspect=20)

plt.tight_layout()
plt.show()