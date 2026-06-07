# %% [markdown]
# ## Encoding

# %% [markdown]
# #### Hoe ziet de input eruit tijdens inference?

# %% [markdown]
# - de gebruiker tekent op een scherm met 28x28 pixels om downscale-berekeningen te vermijden

# %% [markdown]
# #### Hoeveel RAM gebruikt die inputrepresentatie?
# 

# %%
from tensorflow.keras.datasets import mnist
import numpy as np

# %%

(training_data, training_labels), (test_data, test_labels) = mnist.load_data()

# %% [markdown]
# - De inputrepresentatie gebruikt 784 bytes:

# %%
img = training_data[0]
print(f"input bytes:\t{img.nbytes} bytes")

# %%
def get_image_zones(matrix):
    step = 7
    return [
        matrix[
            row * step:(row + 1) * step, 
            col * step:(col + 1) * step
        ]
        for row in range(4)
        for col in range(4)
    ]

# %%
# CODE VAN P3


def color_mean(img):
    return np.mean(img)


# returns arr of matrices, rows, then cols
def subdivide_matrix(matrix, nRows, nCols):
    h, w = matrix.shape

    row_step = h // nRows
    col_step = w // nCols

    return [
        matrix[r * row_step : (r + 1) * row_step, c * col_step : (c + 1) * col_step]
        for r in range(nRows)
        for c in range(nCols)
    ]


def get_subzones(img, p=16):
    nRows, nCols = int(np.sqrt(p)), int(np.sqrt(p))
    return subdivide_matrix(img, nRows, nCols)


def get_subzone_means(subzones):
    return [color_mean(zone) for zone in subzones]


def extract_features(img):
    return [
        color_mean(img),
        *get_subzone_means(get_subzones(img, 16)),  # 16 features using spread operator
    ]

# %%
USED_FEATURES_MASK = [0, 1, 3, 5, 6, 8, 12, 13, 14]

def encode(img, verbose=False):
    all_features = np.array(extract_features(img))
    used_features = all_features[USED_FEATURES_MASK]
    converted_features = used_features.astype(np.uint8)

    if verbose:
        print(f"input image:\t\t{img.nbytes} bytes")
        print(f"features:\t\t{all_features.nbytes} bytes")
        print(f"only used features:\t{used_features.nbytes} bytes")
        print(f"converted features:\t{converted_features.nbytes} bytes")

    return converted_features

# %% [markdown]
# - Ik heb geëxperimenteerd met verschillende vormen van encoding van de image, uiteindelijk ben ik er op terecht gekomen dat ik maar heel erg weinig features gebruik, en van de 17 features die ik heb gebruik ik er maar 9. vandaar mijn besluit om deze 9 te encoden, ik heb:
#   - ongebruikte features weggegood
#   - de features afgerond van `float64` naar `uint8`
# 
# - heb ik deze features toegepast:
#   - normaliseren: Nee
#   - flattenen of 2D laten staan: niet direct maar de output features zijn 1D
#   - binning toepassen op pixelwaarden: ja, ik gebruik sub-zones voor mijn features
#   - ordinale encoding toepassen op pixelintensiteiten: nee, ik heb ze gehouden zoals ze waren, 0-255
#   - pixelwaarden reduceren: ja, van `float64` naar `uint8`
#   - één pixel gebruiken, of alle 784: alle pixels worden gebruikt om de features te berekenen

# %%
encoded_img = encode(img, verbose=True)

# %% [markdown]
# - Om de nieuwe encoding te supporten in de tree moeten de features net wat anders aangeroepen worden, dit is de nieuwe tree:

# %%
decision_tree = {
    "feature": 0,
    "threshold": 20.0,
    "under": {
        "feature": 2,
        "threshold": 10.0,
        "under": {"leaf": 1},
        "over": {"leaf": 7},
    },
    "over": {
        "feature": 6,
        "threshold": 30.0,
        "under": {
            "feature": 5,
            "threshold": 50.0,
            "under": {"leaf": 4},
            "over": {
                "feature": 3,
                "threshold": 25.0,
                "under": {"leaf": 2},
                "over": {"leaf": 9},
            },
        },
        "over": {
            "feature": 4,
            "threshold": 80.0,
            "under": {
                "feature": 8,
                "threshold": 40.0,
                "under": {"leaf": 5},
                "over": {"leaf": 3},
            },
            "over": {
                "feature": 1,
                "threshold": 40.0,
                "under": {
                    "feature": 7,
                    "threshold": 50.0,
                    "under": {"leaf": 6},
                    "over": {"leaf": 0},
                },
                "over": {"leaf": 8},
            },
        },
    },
}

# %%
encoded_img = encode(img)
print(f"RAM 1 afbeelding:\t{encoded_img.nbytes} bytes ({encoded_img.nbytes / 1000} kb)")
print(f"RAM 100 afbeeldingen:\t{100 * encoded_img.nbytes} bytes ({(100 * encoded_img.nbytes) / 1000} kb)")

# %% [markdown]
# - het model zou 1 MB min de grootte van het programma kunnen zijn om in opslag te passen, de image kan in ram blijven en het model zou in gedeelten opgehaald kunnen worden om in ram te passen
# - verder comprimeren: ik heb online wat gevonden over bitpacking maar 9 bytes is al heel erg klein dus dat is denk ik niet heel erg voordelig 
# - informatie verloren: de features zijn afgerond naar uint8 dus daar is een heel klein beetje informatie verloren. er zijn ook 8 ongebruikte features verloren, maar die waren niet nodig.
# - ik zou het cijfer niet meer kunnnen herkennen want ik hou alleen maar de gemiddelde pixelwaarden over van 8/16 zones en een totaal gemiddelde


