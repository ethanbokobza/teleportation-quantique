import numpy as np
import matplotlib.pyplot as plt



# 1. OUTILS DE BASE


def produit_tensoriel(*matrices):
    resultat = np.array([[1]], dtype=complex)
    for matrice in matrices:
        resultat = np.kron(resultat, matrice)
    return resultat


def projecteur(vecteur):
    return vecteur @ vecteur.conj().T


def trace_partielle(rho, sous_systemes_a_garder, dimensions):
    nombre_systemes = len(dimensions)
    sous_systemes_a_garder = list(sous_systemes_a_garder)

    sous_systemes_a_tracer = [
        i for i in range(nombre_systemes)
        if i not in sous_systemes_a_garder
    ]

    tenseur = rho.reshape(dimensions + dimensions)
    nombre_systemes_courant = nombre_systemes

    for s in sorted(sous_systemes_a_tracer, reverse=True):
        tenseur = np.trace(
            tenseur,
            axis1=s,
            axis2=s + nombre_systemes_courant
        )
        nombre_systemes_courant -= 1

    dimensions_reduites = [
        dimensions[i] for i in range(nombre_systemes)
        if i in sous_systemes_a_garder
    ]

    dimension_finale = int(np.prod(dimensions_reduites))
    return tenseur.reshape(dimension_finale, dimension_finale)


def verifier_matrice_densite(rho, tolerance=1e-10):
    trace = np.trace(rho)
    hermitienne = np.allclose(rho, rho.conj().T, atol=tolerance)

    return {
        "trace": trace,
        "trace_correcte": np.isclose(trace, 1, atol=tolerance),
        "hermitienne": hermitienne
    }



# 2. ÉTATS ET OPÉRATEURS QUANTIQUES


ket_0 = np.array([[1], [0]], dtype=complex)
ket_1 = np.array([[0], [1]], dtype=complex)

I2 = np.eye(2, dtype=complex)
I4 = np.eye(4, dtype=complex)

sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)

H = (1 / np.sqrt(2)) * np.array(
    [[1, 1],
     [1, -1]],
    dtype=complex
)


def construire_etats_de_bell():
    phi_plus = (
        produit_tensoriel(ket_0, ket_0)
        + produit_tensoriel(ket_1, ket_1)
    ) / np.sqrt(2)

    phi_moins = (
        produit_tensoriel(ket_0, ket_0)
        - produit_tensoriel(ket_1, ket_1)
    ) / np.sqrt(2)

    psi_plus = (
        produit_tensoriel(ket_0, ket_1)
        + produit_tensoriel(ket_1, ket_0)
    ) / np.sqrt(2)

    psi_moins = (
        produit_tensoriel(ket_0, ket_1)
        - produit_tensoriel(ket_1, ket_0)
    ) / np.sqrt(2)

    return {
        "Phi+": phi_plus,
        "Phi-": phi_moins,
        "Psi+": psi_plus,
        "Psi-": psi_moins
    }


etats_de_bell = construire_etats_de_bell()


def etat_werner(alpha):
    phi_plus = etats_de_bell["Phi+"]
    return alpha * projecteur(phi_plus) + (1 - alpha) * I4 / 4



# 3. ÉTATS ALÉATOIRES SUR LA SPHÈRE DE BLOCH


def etat_pur_aleatoire():
    u = np.random.uniform(-1, 1)
    phi = np.random.uniform(0, 2 * np.pi)
    theta = np.arccos(u)

    psi = (
        np.cos(theta / 2) * ket_0
        + np.exp(1j * phi) * np.sin(theta / 2) * ket_1
    )

    return psi



# 4. PROTOCOLE DE TÉLÉPORTATION


def teleportation_quantique(rho_entree, alpha):
    rho_initial = produit_tensoriel(rho_entree, etat_werner(alpha))

    corrections = {
        "Phi+": I2,
        "Phi-": sigma_z,
        "Psi+": sigma_x,
        # Selon les conventions, on peut aussi rencontrer sigma_z @ sigma_x.
        # La différence correspond à un signe global, sans effet physique
        # sur la fidélité.
        "Psi-": sigma_x @ sigma_z
    }

    rho_sortie = np.zeros((2, 2), dtype=complex)
    probabilites = {}

    for nom_etat, ket_bell in etats_de_bell.items():

        projecteur_bell = projecteur(ket_bell)
        projecteur_total = produit_tensoriel(projecteur_bell, I2)

        p_beta = np.trace(projecteur_total @ rho_initial)
        p_beta = float(np.real_if_close(p_beta))
        probabilites[nom_etat] = p_beta

        rho_projete = projecteur_total @ rho_initial @ projecteur_total

        if p_beta > 1e-12:
            rho_projete_normalise = rho_projete / p_beta

            rho_bob = trace_partielle(
                rho_projete_normalise,
                sous_systemes_a_garder=[2],
                dimensions=[2, 2, 2]
            )

            U_beta = corrections[nom_etat]
            rho_bob_corrige = U_beta @ rho_bob @ U_beta.conj().T

            rho_sortie += p_beta * rho_bob_corrige

    return rho_sortie, probabilites



# 5. FIDÉLITÉ


def fidelite_teleportation(psi, alpha):
    rho_entree = projecteur(psi)
    rho_sortie, _ = teleportation_quantique(rho_entree, alpha)

    F = psi.conj().T @ rho_sortie @ psi
    return float(np.real_if_close(F[0, 0]))


def fidelite_moyenne(alpha, nombre_etats=1000):
    fidelites = []

    for _ in range(nombre_etats):
        psi = etat_pur_aleatoire()
        fidelites.append(fidelite_teleportation(psi, alpha))

    return np.mean(fidelites), np.array(fidelites)


def fidelite_theorique(alpha):
    return (1 + alpha) / 2



# 6. AFFICHAGE DES RÉSULTATS NUMÉRIQUES


def afficher_tableau_valeurs(nombre_etats=2000):
    valeurs_alpha = [0, 0.2, 1 / 3, 0.5, 0.8, 1]

    print("\nValeurs importantes")
    print("-----------------------------------------------")
    print(" alpha      simulation      théorie")
    print("-----------------------------------------------")

    for alpha in valeurs_alpha:
        F_simulee, _ = fidelite_moyenne(alpha, nombre_etats)
        F_theorie = fidelite_theorique(alpha)
        print(f" {alpha:5.3f}       {F_simulee:8.5f}      {F_theorie:8.5f}")

    print("-----------------------------------------------")
    print("Seuil quantique : alpha > 1/3")
    print("Limite classique : F = 2/3\n")



# 7. FIGURES


def tracer_fidelite_moyenne(
    nombre_points_alpha=51,
    nombre_etats=1000,
    nom_fichier="fidelite_moyenne_alpha.png"
):
    valeurs_alpha = np.linspace(0, 1, nombre_points_alpha)

    valeurs_simulation = []
    valeurs_theorie = fidelite_theorique(valeurs_alpha)

    for alpha in valeurs_alpha:
        F_moyenne, _ = fidelite_moyenne(alpha, nombre_etats)
        valeurs_simulation.append(F_moyenne)

    valeurs_simulation = np.array(valeurs_simulation)

    plt.figure(figsize=(8, 5))

    plt.plot(
        valeurs_alpha,
        valeurs_simulation,
        marker="o",
        linestyle="",
        label="Simulation Monte Carlo"
    )

    plt.plot(
        valeurs_alpha,
        valeurs_theorie,
        linestyle="-",
        label=r"Résultat théorique : $\overline{F}=(1+\alpha)/2$"
    )

    plt.axhline(
        2 / 3,
        linestyle="--",
        label=r"Limite classique : $2/3$"
    )

    plt.axvline(
        1 / 3,
        linestyle=":",
        label=r"Seuil : $\alpha = 1/3$"
    )

    plt.xlabel(r"Paramètre de bruit $\alpha$")
    plt.ylabel(r"Fidélité moyenne $\overline{F}(\alpha)$")
    plt.title("Fidélité moyenne de téléportation avec état de Werner")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(nom_fichier, dpi=300)
    plt.show()


def tracer_valeurs_representatives(
    nombre_etats=2000,
    nom_fichier="valeurs_representatives_fidelite.png"
):
    valeurs_alpha = np.array([0, 0.2, 1 / 3, 0.5, 0.8, 1])
    valeurs_simulation = []

    for alpha in valeurs_alpha:
        F_moyenne, _ = fidelite_moyenne(alpha, nombre_etats)
        valeurs_simulation.append(F_moyenne)

    valeurs_simulation = np.array(valeurs_simulation)
    valeurs_theorie = fidelite_theorique(valeurs_alpha)

    plt.figure(figsize=(8, 5))

    plt.plot(
        valeurs_alpha,
        valeurs_theorie,
        linestyle="-",
        label="Valeurs théoriques"
    )

    plt.scatter(
        valeurs_alpha,
        valeurs_simulation,
        s=80,
        label="Valeurs simulées"
    )

    plt.axhline(
        2 / 3,
        linestyle="--",
        label=r"Limite classique : $2/3$"
    )

    plt.axvline(
        1 / 3,
        linestyle=":",
        label=r"Seuil quantique : $\alpha = 1/3$"
    )

    plt.xlabel(r"Paramètre $\alpha$")
    plt.ylabel(r"Fidélité moyenne $\overline{F}$")
    plt.title("Valeurs représentatives de la fidélité moyenne")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(nom_fichier, dpi=300)
    plt.show()



# 8. TESTS DE COHÉRENCE


def verifier_cas_limites():
    print("Tests de cohérence")
    print("-----------------------------------------------")

    for alpha in [0, 1 / 3, 1]:
        F_moyenne, _ = fidelite_moyenne(alpha, nombre_etats=2000)
        print(
            f"alpha = {alpha:.3f}  ->  "
            f"F_simulation ≈ {F_moyenne:.5f}, "
            f"F_théorie = {fidelite_theorique(alpha):.5f}"
        )

    print("-----------------------------------------------\n")


def verifier_normalisation(alpha=1.0):
    psi = etat_pur_aleatoire()
    rho_entree = projecteur(psi)
    rho_sortie, probabilites = teleportation_quantique(rho_entree, alpha)

    verification = verifier_matrice_densite(rho_sortie)

    print("Vérification de normalisation")
    print("-----------------------------------------------")
    print(f"alpha = {alpha}")
    print(f"Trace de rho_sortie : {verification['trace']}")
    print(f"Trace correcte ?     {verification['trace_correcte']}")
    print(f"Hermitienne ?        {verification['hermitienne']}")
    print(f"Somme des probabilités de Bell : {sum(probabilites.values())}")
    print("-----------------------------------------------\n")



# 9. PROGRAMME PRINCIPAL


if __name__ == "__main__":

    np.random.seed(42)

    print("Simulation de téléportation quantique avec état de Werner")
    print("=========================================================")

    verifier_normalisation(alpha=1.0)

    verifier_cas_limites()

    afficher_tableau_valeurs(nombre_etats=2000)

    tracer_fidelite_moyenne(
        nombre_points_alpha=51,
        nombre_etats=1000,
        nom_fichier="fidelite_moyenne_alpha.png"
    )

    tracer_valeurs_representatives(
        nombre_etats=2000,
        nom_fichier="valeurs_representatives_fidelite.png"
    )