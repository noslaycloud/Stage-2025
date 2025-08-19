import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.ndimage import shift as ndi_shift
from EagarTsaiModel import EagarTsai
import time
from scipy.integrate import fixed_quad 
# ========== MODÈLE DE DIFFUSION PERSONNALISÉ (sans classe) ==========

# ----------- Paramètres matériaux et laser ------------
A, P = 0.2, 200                                       # absorptivité (A) et puissance laser (P)
rho, cp = 7910, 505                                 # densité et capacité calorifique
k = 21.5                                              # conductivité thermique
D = k/(rho * cp)                                     # diffusivité = k/(ρ·cₚ)
sigma = 13e-6                                        # rayon du spot (σ)
V = 0.8                                              # vitesse de balayage
z = 20e-6                                            # profondeur de calcul
T_melt = 4000                                    # température de fusion (plafond)
L_f = 2.6e5                                          # chaleur latente (stockée, non réinjectée)

# ----------- Paramètres de simulation ----------------
delta_t = 50e-6                                     # pas de temps (Δt)

# ----------- Paramètres de trajectoire ----------------
x_start = -0e-3                                    # position de début (m) - MODIFIABLE
x_end = 0.5e-3                                       # position de fin (m) - MODIFIABLE
total_distance = x_end - x_start                     # longueur totale de la piste
dx_seg = V * delta_t                                 # distance parcourue par segment

# ------------- Construction de la grille ------------
nx = 241                                            # nombre de points en x et y
x = np.linspace(-1e-3, 1e-3, nx)                     # vecteur x (mm → m)
y = x.copy()                                        # vecteur y identique à x
X, Y = np.meshgrid(x, y)                             # matrices 2D pour vectorisation
dx = x[1] - x[0]                                     # pas de grille
center_idx = nx // 2                                # index du centre (0,0)

def motif_gauss(dt):
    motif = np.zeros_like(X)
    norm = (A * P) / (rho * cp * np.sqrt(4 * np.pi**3 * D))

    def integrand(tau, x0, y0):
        tau = np.atleast_1d(tau)
        s2 = sigma**2 + 2 * D * tau
        exp1 = ((x0 - V * tau)**2 + y0**2) / (2 * sigma**2 + 4 * D * tau)
        exp2 = np.where(tau > 0, z**2 / (4 * D * tau), 0.0)
        exponent = -exp1 - exp2
        return tau**(-0.5) / s2 * np.exp(exponent)

    # Pour chaque point (X, Y), calcul de l'intégrale selon la formule
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            I, _ = fixed_quad(integrand, 0, dt, args=(X[i, j], Y[i, j]), n=50)
            motif[i, j] = norm * I
    return motif

def kernel_gauss(dt):                               # noyau gaussien 2-D pour diffusion
    sigma_d = np.sqrt(4 * D * dt)                   # écart-type diffusion
    r = int(4 * sigma_d / dx)                       # rayon en points
    xx = np.arange(-r, r+1) * dx                    # coordonnées noyau
    Xg, Yg = np.meshgrid(xx, xx)                    # matrices pour Xg et Yg
    G = np.exp(-(Xg**2 + Yg**2) / (4 * D * dt))     # gaussienne 2-D
    return G / G.sum()                              # normalisation

def shift_nn(arr, xm):                              # translation nearest-neighbor
    s = xm / dx                                    # décalage en points
    if abs(s - round(s)) < 1e-6:                   # si entier
        return np.roll(arr, int(round(s)), axis=1) # décalage sans interpolation
    return ndi_shift(arr, (0, s), order=0, mode='constant', cval=0.0)  # sinon voisin le plus proche


def simulate_diffusion_step(T_field, laser_pos, dt):
    """Un pas de simulation du modèle de diffusion"""
    # dépôt de la gaussienne décalée
    motif = motif_gauss(dt)
    inc = shift_nn(motif, laser_pos)
                                    

    # diffusion isotrope
    kernel = kernel_gauss(dt)
    T_field = signal.fftconvolve(T_field, kernel, mode='same') + inc
    T_field = np.minimum(T_field, T_melt)
    T_field=+inc
    
    return T_field

def get_temperature_at_point_diffusion(T_field, x_point, y_point):
    """Récupère la température à un point donné pour le modèle de diffusion"""
    ix = np.argmin(np.abs(x - x_point))
    iy = np.argmin(np.abs(y - y_point))
    return T_field[iy, ix]

# ========== FONCTIONS DE COMPARAISON ==========

def get_eagartsai_temperature(zz, x_point, y_point):
    """Récupère la température du modèle EagarTsai à un point donné"""
    try:
        xs, ys = zz.xs, zz.ys
        ix = np.argmin(np.abs(xs - x_point))
        iy = np.argmin(np.abs(ys - y_point))
        
        # Vérifier que le point est dans la grille
        if ix >= len(xs) or iy >= len(ys) or ix < 0 or iy < 0:
            print(f"Point ({x_point*1e3:.2f}, {y_point*1e3:.2f}) mm hors grille EagarTsai")
            return 0
            
        # EagarTsai utilise theta[x, y, z] avec z=-1 pour la surface
        if hasattr(zz, 'theta'):
            temp = zz.theta[ix, iy, -1]  # Surface (z=-1)
        else:
            return 0
            
        return temp if not np.isnan(temp) else 0
    except Exception as e:
        print(f"Erreur extraction température EagarTsai: {e}")
        return 0

def comparaison_champs_temperature(x_point=0, y_point=0, temps_simulation=125e-6, 
                                 resolution_eagar=10e-6):
    """
    Compare uniquement les champs de température des deux modèles
    
    Parameters:
    - x_point, y_point: coordonnées du point de comparaison (m)
    - temps_simulation: durée de simulation (s)
    - resolution_eagar: résolution pour EagarTsai (m)
    """
    
    print("=== COMPARAISON DES CHAMPS DE TEMPÉRATURE ===")
    print(f"Point de référence: ({x_point*1e3:.2f}, {y_point*1e3:.2f}) mm")
    print(f"Temps de simulation: {temps_simulation*1e6:.0f} µs")
    print("-" * 50)
    
    # ========== MODÈLE EAGAR-TSAI ==========
    print("1. Simulation EagarTsai...")
    start_time = time.time()
    
    zz = EagarTsai(resolution=resolution_eagar, bc='flux', spacing=200e-6)
    
    print(f"   Grille EagarTsai: x=[{zz.xs[0]*1e3:.2f}, {zz.xs[-1]*1e3:.2f}] mm, y=[{zz.ys[0]*1e3:.2f}, {zz.ys[-1]*1e3:.2f}] mm")
    print(f"   Taille grille: {len(zz.xs)}x{len(zz.ys)}x{len(zz.zs)}")
    
    # Simulation EagarTsai
    zz.forward(temps_simulation, 0)  # angle = 0 (horizontal)
    
    # Température au point de référence
    temp_eagar_final = get_eagartsai_temperature(zz, x_point, y_point)
    
    time_eagar = time.time() - start_time
    print(f"   Temps de calcul: {time_eagar:.3f} s")
    print(f"   Température au point: {temp_eagar_final:.0f} K")
    
    # ========== MODÈLE DE DIFFUSION ==========
    print("2. Simulation modèle de diffusion...")
    start_time = time.time()
    
    # Initialisation
    T_field = np.zeros_like(X)                          # champ de température initial
    laser_pos = x_start                                 # position initiale du laser
    current_time = 0
    last_x = None
    merge_d = 2 * sigma
    
    # Simulation
    nb_pas = int(temps_simulation / delta_t)
    
    for i in range(nb_pas):
        # Position du segment
        pos = laser_pos if last_x is None or abs(laser_pos - last_x) >= merge_d else last_x
        last_x = pos

        # dépôt de la gaussienne décalée
        motif = motif_gauss(delta_t)
        inc = shift_nn(motif, pos)
        T_field += inc                                  

        # diffusion isotrope
        kernel = kernel_gauss(delta_t)
        T_field = signal.fftconvolve(T_field, kernel, mode='same') + inc
        T_field = np.minimum(T_field, T_melt)
        
        # Avancer le laser
        laser_pos += V * delta_t
        current_time += delta_t
    
    # Température au point de référence
    temp_diff_final = get_temperature_at_point_diffusion(T_field, x_point, y_point)
    
    time_diffusion = time.time() - start_time
    print(f"   Temps de calcul: {time_diffusion:.3f} s")
    print(f"   Température au point: {temp_diff_final:.0f} K")
    
    # ========== AFFICHAGE DES CHAMPS ==========
    print("\n3. Affichage des champs de température...")
    
    # Récupération du champ EagarTsai
    if hasattr(zz, 'theta'):
        temp_field_eagar = zz.theta[:, :, -1].T  # Surface, transposée pour alignement avec votre convention
        # Interpoler sur la grille de votre modèle pour comparaison visuelle
        from scipy.interpolate import RegularGridInterpolator
        
        # Créer l'interpolateur
        interp_func = RegularGridInterpolator((zz.xs, zz.ys), zz.theta[:, :, -1], 
                                            bounds_error=False, fill_value=300)
        
        # Interpoler sur votre grille
        X_flat = X.ravel()
        Y_flat = Y.ravel()
        points = np.column_stack([X_flat, Y_flat])
        temp_interp = interp_func(points).reshape(X.shape)
        
        print(f"   Champ EagarTsai interpolé sur grille diffusion")
        print(f"   Température max interpolée: {np.max(temp_interp):.0f} K")
        
        # Utiliser le champ interpolé pour l'affichage
        temp_field_eagar_display = temp_interp
        
    else:
        temp_field_eagar = np.zeros((len(zz.xs), len(zz.ys)))
        temp_field_eagar_display = np.zeros_like(X)
        print("   Attention: pas de champ theta trouvé dans EagarTsai")
    
    # Création de la figure avec 2 sous-graphiques
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # 1. Champ EagarTsai
    im1 = ax1.imshow(temp_field_eagar_display, extent=[-2, 2, -2, 2], 
                    origin='lower', cmap='hot', vmin=300, vmax=T_melt)
    ax1.plot(x_point*1e3, y_point*1e3, 'wo', markersize=10, 
             markeredgecolor='black', markeredgewidth=2, label='Point de référence')
    ax1.set_title(f'EagarTsai - Champ de température (interpolé)\nT = {temp_eagar_final:.0f} K au point', 
                  fontsize=14, fontweight='bold')
    ax1.set_xlabel('x (mm)', fontsize=12)
    ax1.set_ylabel('y (mm)', fontsize=12)
    cbar1 = plt.colorbar(im1, ax=ax1, label='Température (K)')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Champ diffusion
    im2 = ax2.imshow(T_field, extent=[-2, 2, -2, 2], 
                    origin='lower', cmap='hot', vmin=300, vmax=T_melt)
    ax2.plot(x_point*1e3, y_point*1e3, 'wo', markersize=10, 
             markeredgecolor='black', markeredgewidth=2, label='Point de référence')
    ax2.set_title(f'Modèle Diffusion - Champ de température\nT = {temp_diff_final:.0f} K au point', 
                  fontsize=14, fontweight='bold')
    ax2.set_xlabel('x (mm)', fontsize=12)
    ax2.set_ylabel('y (mm)', fontsize=12)
    cbar2 = plt.colorbar(im2, ax=ax2, label='Température (K)')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # Ajout d'informations de comparaison
    diff_abs = abs(temp_eagar_final - temp_diff_final)
    diff_rel = diff_abs / max(temp_eagar_final, temp_diff_final) * 100
    
    fig.suptitle(f'Comparaison des champs de température après {temps_simulation*1e6:.0f} µs\n' +
                f'Différence au point: {diff_abs:.0f} K ({diff_rel:.1f}%)', 
                fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # ========== RÉSUMÉ COMPARATIF ==========
    print("\n=== RÉSUMÉ COMPARATIF ===")
    print(f"Températures au point ({x_point*1e3:.1f}, {y_point*1e3:.1f}) mm:")
    print(f"  • EagarTsai: {temp_eagar_final:.0f} K")
    print(f"  • Diffusion: {temp_diff_final:.0f} K")
    print(f"  • Différence: {diff_abs:.0f} K ({diff_rel:.1f}%)")
    
    print(f"\nPerformances:")
    print(f"  • EagarTsai: {time_eagar:.3f} s")
    print(f"  • Diffusion: {time_diffusion:.3f} s")
    print(f"  • Ratio: {time_eagar/time_diffusion:.1f}x")
    
    return {
        'eagartsai': {
            'temp_finale': temp_eagar_final,
            'champ_final': temp_field_eagar,
            'champ_interpolé': temp_field_eagar_display,
            'temps_calcul': time_eagar,
            'grille_xs': zz.xs,
            'grille_ys': zz.ys
        },
        'diffusion': {
            'temp_finale': temp_diff_final,
            'champ_final': T_field,
            'temps_calcul': time_diffusion
        },
        'comparaison': {
            'diff_absolue': diff_abs,
            'diff_relative': diff_rel
        }
    }

def comparaison_multi_points_champs():
    """
    Compare les champs de température en testant plusieurs points de référence
    """
    print("\n=== COMPARAISON MULTI-POINTS - CHAMPS UNIQUEMENT ===")
    
    # Points d'intérêt
    points = [
        (0, 0, "Centre"),
        (0.2e-3, 0, "200µm droite"),
        (-0.2e-3, 0, "200µm gauche"),
        (0, 0.1e-3, "100µm haut"),
        (0, -0.1e-3, "100µm bas")
    ]
    
    for i, (x, y, nom) in enumerate(points):
        print(f"\n--- Point {i+1}: {nom} ({x*1e3:.1f}, {y*1e3:.1f}) mm ---")
        
        result = comparaison_champs_temperature(x_point=x, y_point=y, 
                                              temps_simulation=125e-6)
        
        print(f"Écart relatif: {result['comparaison']['diff_relative']:.1f}%")

# ========== UTILISATION ==========
if __name__ == "__main__":
    
    # Comparaison avec visualisation des champs uniquement
    print("=== COMPARAISON DES CHAMPS DE TEMPÉRATURE ===")
    result = comparaison_champs_temperature(x_point=0, y_point=0, 
                                          temps_simulation=125e-6)
    
    print("\n" + "="*60 + "\n")
    
    # Option: tester plusieurs points
    print("Voulez-vous tester plusieurs points ? (décommentez la ligne suivante)")
    # comparaison_multi_points_champs()