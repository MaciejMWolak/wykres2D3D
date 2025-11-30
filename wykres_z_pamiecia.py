import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Parametry
alpha_range = np.linspace(-10, 10, 100)
beta_range = np.linspace(-10, 10, 100)
Alpha, Beta = np.meshgrid(alpha_range, beta_range)


# 1. FUNKCJA WAGOWA μ(α,β) - WARTOŚCI DODATNIE I UJEMNE
def mu_function_random(alpha, beta):
    random_values = np.random.uniform(-1, 1, alpha.shape)
    spatial_structure = np.exp(-(alpha ** 2 + beta ** 2) / 50)
    random_values = random_values * spatial_structure
    return random_values


# Generujemy losową funkcję wagową
mu_values = mu_function_random(Alpha, Beta)

# 2. DZIEDZINA TRÓJKĄTA PREISACHA (β ≤ α)
triangle_domain = np.zeros_like(Alpha)
triangle_domain[Beta <= Alpha] = 1
mu_values_domain = mu_values * triangle_domain

# 3. LICZENIE WARTOŚCI DODATNICH I UJEMNYCH
positive_values = mu_values_domain[mu_values_domain > 0]
negative_values = mu_values_domain[mu_values_domain < 0]

print("=== ANALIZA WARTOŚCI ===")
print(f"Wartości dodatnie: {len(positive_values)} punktów")
print(f"Wartości ujemne: {len(negative_values)} punktów")
print(f"Suma wartości dodatnich: {np.sum(positive_values):.6f}")
print(f"Suma wartości ujemnych: {np.sum(negative_values):.6f}")


# 4. SYMULACJA HISTEREZY Z PAMIĘCIĄ - FRAGMENT SINUSOIDY
def simulate_hysteresis_with_memory(x_input, positive_sum, negative_sum):
    y_output = []
    current_state = 0
    memory_positive = 0
    memory_negative = 0

    for x in x_input:
        # Efekt pamięci
        if x > 0:
            memory_positive += 0.1 * abs(x)
            memory_negative = max(0, memory_negative - 0.05)
        else:
            memory_negative += 0.1 * abs(x)
            memory_positive = max(0, memory_positive - 0.05)

        # Obliczamy odpowiedź z uwzględnieniem pamięci
        if x >= 5:
            response = positive_sum * (1 + 0.5 * memory_positive)
            current_state = response
        elif x <= -5:
            response = negative_sum * (1 + 0.5 * memory_negative)
            current_state = response
        else:
            response = current_state * (1 - 0.1 * abs(x) / 10)

        y_output.append(response)

    return y_output


# Generujemy FRAGMENT sinusoidy (1.5 okresu)
t = np.linspace(0, 3 * np.pi, 300)  # Tylko 1.5 okresu
x_input = 8 * np.sin(t)  # Fragment sinusoidy

positive_sum = np.sum(positive_values)
negative_sum = np.sum(negative_values)
y_output = simulate_hysteresis_with_memory(x_input, positive_sum, negative_sum)

# 5. Mniejsze wykresy
fig = plt.figure(figsize=(15, 10))

# Wykres 3D - wartości dodatnie/ujemne
ax1 = fig.add_subplot(231, projection='3d')
positive_mask = mu_values_domain > 0
negative_mask = mu_values_domain < 0

ax1.scatter(Alpha[positive_mask], Beta[positive_mask],
            mu_values_domain[positive_mask], c='red', alpha=0.6, s=0.5, label='Dodatnie')
ax1.scatter(Alpha[negative_mask], Beta[negative_mask],
            mu_values_domain[negative_mask], c='blue', alpha=0.6, s=0.5, label='Ujemne')
ax1.set_xlabel('α')
ax1.set_ylabel('β')
ax1.set_zlabel('μ(α,β)')
ax1.set_title('Wartości ± funkcji wagowej')
ax1.legend(fontsize=8)

# Wykres 2D - mapa kolorów
ax2 = fig.add_subplot(232)
contour = ax2.contourf(Alpha, Beta, mu_values_domain, levels=30, cmap='RdBu_r')
ax2.plot(alpha_range, alpha_range, 'k-', linewidth=1)
ax2.set_xlabel('α')
ax2.set_ylabel('β')
ax2.set_title('Mapa wartości μ(α,β)')
ax2.set_aspect('equal')
plt.colorbar(contour, ax=ax2, shrink=0.8)

# Wykres histerezy - FRAGMENT SINUSOIDY
ax3 = fig.add_subplot(233)
ax3.plot(x_input, y_output, 'b-', linewidth=1.5)
ax3.set_xlabel('Wejście x(t)')
ax3.set_ylabel('Wyjście y(t)')
ax3.set_title('Histereza - fragment sinusoidy')
ax3.grid(True, alpha=0.3)

# Wykres czasowy - FRAGMENT SINUSOIDY
ax4 = fig.add_subplot(234)
ax4.plot(t, x_input, 'g-', linewidth=1.5, label='Wejście x(t)')
ax4.plot(t, y_output, 'r-', linewidth=1.5, label='Wyjście y(t)')
ax4.set_xlabel('Czas')
ax4.set_ylabel('Wartość')
ax4.set_title('Fragment sinusoidy w czasie')
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

# Wykres bilansu
ax5 = fig.add_subplot(235)
categories = ['Dodatnie', 'Ujemne', 'Bilans']
values = [np.sum(positive_values), np.sum(negative_values),
          np.sum(positive_values) + np.sum(negative_values)]
colors = ['red', 'blue', 'green']

bars = ax5.bar(categories, values, color=colors, alpha=0.7)
ax5.set_ylabel('Suma wartości')
ax5.set_title('Bilans wartości ±')
ax5.grid(True, alpha=0.3)

for bar, value in zip(bars, values):
    ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f'{value:.3f}', ha='center', va='bottom', fontsize=8)

# Wykres pętli histerezy - FRAGMENT SINUSOIDY
ax6 = fig.add_subplot(236)
increasing = np.where(np.diff(x_input) > 0)[0]
decreasing = np.where(np.diff(x_input) < 0)[0]

ax6.plot(x_input[increasing], np.array(y_output)[increasing],
         'r-', linewidth=1.5, label='Rosnące')
ax6.plot(x_input[decreasing], np.array(y_output)[decreasing],
         'b-', linewidth=1.5, label='Malejące')
ax6.set_xlabel('Wejście x(t)')
ax6.set_ylabel('Wyjście y(t)')
ax6.set_title('Pętla histerezy - fragment')
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\nAmplituda odpowiedzi: {max(y_output) - min(y_output):.3f}")
print(f"Fragment sinusoidy: {len(t)} punktów (1.5 okresu)")