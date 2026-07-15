# =============================================================================
# PROTOCOLO COMPUTACIONAL PARA AQUISIÇÃO E ANÁLISE DE SINAIS DE EEG
# Aluna: Paolla Giselle Ribeiro
# UESC - Ciência da Computação - 2026
# Dataset: STEW - Simultaneous Task EEG Workload
# =============================================================================

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import signal
from scipy.signal import butter, filtfilt, iirnotch
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, accuracy_score,
                             precision_score, recall_score, cohen_kappa_score)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

# Caminho para a pasta com os arquivos .txt do dataset stew
DATA_PATH = "./data"
RESULTS_PATH = "./resultados"
os.makedirs(RESULTS_PATH, exist_ok=True)

# Parâmetros do dispositivo Emotiv EPOC (STEW dataset)
FS = 128          # Frequência de amostragem em Hz(quantidade de leituras elétricas por s)
N_CHANNELS = 14   # Número de canais EEG

# Nomes dos canais (Sistema internacional 10-20)
CHANNEL_NAMES = ['AF3', 'F7', 'F3', 'FC5', 'T7', 'P7',
                 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4']

# Bandas de frequência cerebrais
FREQUENCY_BANDS = {
    'Delta':  (0.5, 4),
    'Theta':  (4,   8),
    'Alpha':  (8,  13),
    'Beta':   (13, 30),
    'Gamma':  (30, 45)
}

print("=" * 60)
print("  PROTOCOLO COMPUTACIONAL - ANÁLISE DE SINAIS DE EEG")
print("  Dataset: STEW | UESC - Ciência da Computação - 2026")
print("=" * 60)


# =============================================================================
# ETAPA 1 — AQUISIÇÃO E CARREGAMENTO DOS DADOS
# =============================================================================

def carregar_dados(data_path):
    """
    Carrega todos os arquivos .txt do dataset STEW.
    Retorna os sinais e os rótulos (0 = repouso, 1 = carga cognitiva).
    """
    print("\n[ETAPA 1] Carregando dados brutos do dataset STEW...")

    sinais = []
    rotulos = []
    participantes = []

    arquivos = sorted(os.listdir(data_path))
    arquivos_txt = [f for f in arquivos if f.endswith('.txt') and f != 'ratings.txt']

    for arquivo in arquivos_txt:
        caminho = os.path.join(data_path, arquivo)
        try:
            dados = np.loadtxt(caminho)

            # Verifica se o arquivo tem 14 canais
            if dados.ndim == 2 and dados.shape[1] == N_CHANNELS:
                sinais.append(dados)

                # Define rótulo: 'lo' = repouso (0), 'hi' = carga cognitiva (1)
                rotulo = 0 if '_lo' in arquivo else 1
                rotulos.append(rotulo)

                # Extrai número do participante
                participante = arquivo.split('_')[0]
                participantes.append(participante)

        except Exception as e:
            print(f"  Aviso: não foi possível carregar {arquivo} — {e}")

    print(f"  {len(sinais)} arquivos carregados com sucesso.")
    print(f"  Participantes: {len(set(participantes))}")
    print(f"  Condição repouso (lo): {rotulos.count(0)} arquivos")
    print(f"  Condição cognitiva (hi): {rotulos.count(1)} arquivos")

    return sinais, np.array(rotulos), participantes


# =============================================================================
# ETAPA 2 — PRÉ-PROCESSAMENTO
# =============================================================================

def filtro_passa_banda(sinal, lowcut, highcut, fs, ordem=4):
    """Aplica filtro Butterworth passa-banda ao sinal."""
    nyq = fs / 2.0
    low = lowcut / nyq
    high = highcut / nyq
    low = max(low, 0.001)
    high = min(high, 0.999)
    b, a = butter(ordem, [low, high], btype='band')
    return filtfilt(b, a, sinal, axis=0)


def filtro_notch(sinal, freq_notch=60, fs=128, qualidade=30):
    """
    Remove interferência da rede elétrica (ruído de linha).
    Aplica filtro notch em 60 Hz e harmônicos.
    """
    for freq in [60, 120]:
        if freq < fs / 2:
            b, a = iirnotch(freq, qualidade, fs)
            sinal = filtfilt(b, a, sinal, axis=0)
    return sinal


def referenciar_media_comum(sinal):
    """
    Aplica referenciamento por média comum (CAR).
    Subtrai a média de todos os canais de cada amostra, reduzindo ruídos comuns a todos os eletrodos.
    """
    media = np.mean(sinal, axis=1, keepdims=True)
    return sinal - media


def detectar_canais_ruidosos(sinal, limiar_std=5.0):
    """
    Detecta canais ruidosos com base no desvio padrão.
    Canais com std muito acima da média são considerados ruidosos.
    """
    std_canais = np.std(sinal, axis=0)
    media_std = np.mean(std_canais)
    canais_ruins = np.where(std_canais > limiar_std * media_std)[0]
    return canais_ruins


def interpolar_canais_ruins(sinal, canais_ruins):
    """
    Interpola canais ruidosos pela média dos canais vizinhos.
    """
    sinal_corrigido = sinal.copy()
    for canal in canais_ruins:
        vizinhos = []
        if canal > 0:
            vizinhos.append(canal - 1)
        if canal < sinal.shape[1] - 1:
            vizinhos.append(canal + 1)
        if vizinhos:
            sinal_corrigido[:, canal] = np.mean(sinal[:, vizinhos], axis=1)
            print(f"    Canal {CHANNEL_NAMES[canal]} interpolado.")
    return sinal_corrigido


def remover_artefatos_amplitude(sinal, limiar_uv=150):
    """
    Remove segmentos com amplitude extrema (artefatos musculares, de movimento ou de piscada ocular).
    Marca amostras onde qualquer canal ultrapassa o limiar.
    """
    amplitude_maxima = np.max(np.abs(sinal), axis=1)
    mascara_limpa = amplitude_maxima < limiar_uv
    return sinal[mascara_limpa], mascara_limpa


def preprocessar_sinal(sinal, fs=FS):
    """
    Pipeline completo de pré-processamento:
    1. Filtro passa-banda (0.5–45 Hz)
    2. Filtro notch (60 Hz — rede elétrica)
    3. Detecção e interpolação de canais ruidosos
    4. Referenciamento por média comum (CAR)
    5. Remoção de artefatos por amplitude
    """
    # 1. Filtro passa-banda
    sinal = filtro_passa_banda(sinal, lowcut=0.5, highcut=45, fs=fs)

    # 2. Filtro notch — remove ruído de linha elétrica
    sinal = filtro_notch(sinal, freq_notch=60, fs=fs)

    # 3. Detecção e interpolação de canais ruidosos
    canais_ruins = detectar_canais_ruidosos(sinal)
    if len(canais_ruins) > 0:
        sinal = interpolar_canais_ruins(sinal, canais_ruins)

    # 4. Referenciamento por média comum
    sinal = referenciar_media_comum(sinal)

    # 5. Remoção de artefatos por amplitude
    sinal, _ = remover_artefatos_amplitude(sinal)

    return sinal


def preprocessar_todos(sinais):
    """Aplica o pré-processamento a todos os sinais carregados."""
    print("\n[ETAPA 2] Aplicando pré-processamento...")
    sinais_processados = []
    for i, sinal in enumerate(sinais):
        sinal_proc = preprocessar_sinal(sinal)
        sinais_processados.append(sinal_proc)
    print(f"  Pré-processamento concluído para {len(sinais_processados)} sinais.")
    return sinais_processados


# =============================================================================
# ETAPA 3 — EXTRAÇÃO DE CARACTERÍSTICAS
# =============================================================================

def calcular_psd_banda(sinal, banda, fs=FS):
    """
    Calcula a Densidade Espectral de Potência (PSD) média
    de um sinal em uma banda de frequência específica,
    usando o método de Welch.
    """
    lowcut, highcut = banda
    freqs, psd = signal.welch(sinal, fs=fs, nperseg=fs*2, axis=0)
    idx_banda = np.where((freqs >= lowcut) & (freqs <= highcut))[0]
    if len(idx_banda) == 0:
        return np.zeros(sinal.shape[1])
    potencia_banda = np.mean(psd[idx_banda, :], axis=0)
    return potencia_banda


def extrair_caracteristicas(sinal, fs=FS):
    """
    Extrai características de cada sinal processado:
    - Potência absoluta em cada banda (Delta, Theta, Alpha, Beta, Gamma)
    - Potência relativa em cada banda (normalizada pela potência total)
    - Razão Theta/Alpha (indicador de carga cognitiva)
    - Razão Beta/Alpha (indicador de alerta)

    Retorna um vetor de características 1D para uso no classificador.
    """
    vetor = []
    potencias = {}

    # Potência absoluta por banda
    for nome_banda, intervalo in FREQUENCY_BANDS.items():
        pot = calcular_psd_banda(sinal, intervalo, fs)
        potencias[nome_banda] = pot
        vetor.extend(pot)  # 14 valores por banda

    # Potência total (soma de todas as bandas)
    pot_total = sum(potencias.values())
    pot_total_segura = np.where(pot_total == 0, 1e-10, pot_total)

    # Potência relativa por banda
    for nome_banda in FREQUENCY_BANDS:
        pot_relativa = potencias[nome_banda] / pot_total_segura
        vetor.extend(pot_relativa)

    # Razões espectrais relevantes para estados cognitivos
    razao_theta_alpha = potencias['Theta'] / (potencias['Alpha'] + 1e-10)
    razao_beta_alpha = potencias['Beta'] / (potencias['Alpha'] + 1e-10)
    vetor.extend(razao_theta_alpha)
    vetor.extend(razao_beta_alpha)

    return np.array(vetor)


def extrair_todas_caracteristicas(sinais_processados):
    """Extrai características de todos os sinais."""
    print("\n[ETAPA 3] Extraindo características...")
    X = []
    for sinal in sinais_processados:
        features = extrair_caracteristicas(sinal)
        X.append(features)
    X = np.array(X)
    print(f"  Matriz de características: {X.shape[0]} amostras × {X.shape[1]} features")
    print(f"  Bandas extraídas: {list(FREQUENCY_BANDS.keys())}")
    print(f"  Features por sinal: potência absoluta + relativa + razões espectrais")
    return X


def nomes_features():
    """
    Gera os nomes de todas as 168 features, seguindo exatamente a mesma
    ordem de montagem usada em extrair_caracteristicas():
    1. Potência absoluta por banda (5 bandas x 14 canais = 70)
    2. Potência relativa por banda (5 bandas x 14 canais = 70)
    3. Razão Theta/Alpha por canal (14)
    4. Razão Beta/Alpha por canal (14)
    Necessário para identificar, no relatório de importância, a qual
    banda/canal/razão cada uma das 168 colunas de X corresponde.
    """
    nomes = []
    for nome_banda in FREQUENCY_BANDS:
        for canal in CHANNEL_NAMES:
            nomes.append(f'{nome_banda}_Abs_{canal}')
    for nome_banda in FREQUENCY_BANDS:
        for canal in CHANNEL_NAMES:
            nomes.append(f'{nome_banda}_Rel_{canal}')
    for canal in CHANNEL_NAMES:
        nomes.append(f'RazaoThetaAlpha_{canal}')
    for canal in CHANNEL_NAMES:
        nomes.append(f'RazaoBetaAlpha_{canal}')
    return nomes


# =============================================================================
# ETAPA 4 — TREINAMENTO E AVALIAÇÃO DOS MODELOS
# =============================================================================

def treinar_avaliar_modelos(X, y):
    """
    Treina e avalia dois classificadores:
    - Random Forest
    - SVM 
    Usa validação cruzada estratificada (5-fold) para avaliação robusta.
    Retorna os resultados de ambos os modelos.
    """
    print("\n[ETAPA 4] Treinando e avaliando modelos de Machine Learning...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    modelos = {
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            ))
        ]),
        'SVM': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=42
            ))
        ])
    }

    resultados = {}

    for nome, modelo in modelos.items():
        print(f"\n  Modelo: {nome}")

        # Validação cruzada — acurácia
        scores_acc = cross_val_score(modelo, X, y, cv=cv,
                                     scoring='accuracy', n_jobs=-1)
        scores_f1 = cross_val_score(modelo, X, y, cv=cv,
                                    scoring='f1_weighted', n_jobs=-1)

        print(f"    Acurácia média:  {scores_acc.mean():.4f} ± {scores_acc.std():.4f}")
        print(f"    F1-score médio:  {scores_f1.mean():.4f} ± {scores_f1.std():.4f}")

        resultados[nome] = {
            'modelo': modelo,
            'acuracia_media': scores_acc.mean(),
            'acuracia_std': scores_acc.std(),
            'f1_medio': scores_f1.mean(),
            'f1_std': scores_f1.std(),
            'scores_acc': scores_acc
        }

    return resultados

# =============================================================================
# ETAPA 5 — AVALIAÇÃO FINAL E GERAÇÃO DE FIGURAS
# =============================================================================

def gerar_matriz_confusao(modelo, X, y, nome_modelo, results_path):
    """
    Gera e salva a matriz de confusão do modelo, e calcula métricas
    complementares (precisão, recall, especificidade e Kappa de Cohen)
    derivadas da matriz de confusão agregada das predições obtidas
    via validação cruzada (cross_val_predict).
    """
    from sklearn.model_selection import cross_val_predict
    y_pred = cross_val_predict(modelo, X, y,
                               cv=StratifiedKFold(n_splits=5,
                                                  shuffle=True,
                                                  random_state=42))

    cm = confusion_matrix(y, y_pred)
    labels = ['Repouso', 'Carga Cognitiva']

    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=True, cmap='Blues')
    ax.set_ylabel('Classe Real', fontsize=12)
    ax.set_xlabel('Classe Prevista', fontsize=12)
    ax.set_title(f'Matriz de Confusão — {nome_modelo}', fontsize=13, pad=12)
    plt.tight_layout()

    caminho = os.path.join(results_path, f'matriz_confusao_{nome_modelo.replace(" ", "_")}.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Figura salva: {caminho}")

    print(f"\n  Relatório de Classificação — {nome_modelo}:")
    print(classification_report(y, y_pred, target_names=labels))

    # Métricas complementares (classe 1 = Carga Cognitiva como positiva)
    # Precisão e Recall/Sensibilidade da classe "Carga Cognitiva"
    precisao = precision_score(y, y_pred, pos_label=1)
    recall = recall_score(y, y_pred, pos_label=1)

    # Especificidade = capacidade de identificar corretamente a classe "Repouso"
    # TN / (TN + FP), extraído diretamente da matriz de confusão
    tn, fp, fn, tp = cm.ravel()
    especificidade = tn / (tn + fp)

    # Kappa de Cohen — concordância entre predito e real, corrigida pelo acaso
    kappa = cohen_kappa_score(y, y_pred)

    print(f"    Precisão (Carga Cognitiva):       {precisao:.4f}")
    print(f"    Recall/Sensibilidade (Carga Cog.): {recall:.4f}")
    print(f"    Especificidade (Repouso):          {especificidade:.4f}")
    print(f"    Kappa de Cohen:                    {kappa:.4f}")

    metricas_extra = {
        'precisao_carga': precisao,
        'recall_carga': recall,
        'especificidade_repouso': especificidade,
        'kappa': kappa
    }

    return y_pred, metricas_extra


def plotar_curva_roc(resultados, X, y, results_path):
    """
    Gera a curva ROC e calcula a AUC para todos os modelos avaliados,
    a partir das probabilidades preditas via validação cruzada estratificada
    (mesmo esquema de partições k=5 usado nas demais métricas).
    A classe positiva considerada é 1 (Carga Cognitiva).
    """
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_curve, auc

    print("\n  Gerando curva ROC comparativa...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cores = {'Random Forest': 'steelblue', 'SVM': 'tomato'}

    fig, ax = plt.subplots(figsize=(7, 6))
    aucs = {}

    for nome, res in resultados.items():
        probas = cross_val_predict(res['modelo'], X, y, cv=cv,
                                   method='predict_proba')[:, 1]
        fpr, tpr, _ = roc_curve(y, probas)
        roc_auc = auc(fpr, tpr)
        aucs[nome] = roc_auc

        ax.plot(fpr, tpr, color=cores.get(nome, None), linewidth=2,
                label=f'{nome} (AUC = {roc_auc:.2f})')

    ax.plot([0, 1], [0, 1], linestyle='--', color='gray',
            label='Classificador aleatório (AUC = 0.50)')

    ax.set_xlabel('Taxa de Falsos Positivos (1 - Especificidade)', fontsize=12)
    ax.set_ylabel('Taxa de Verdadeiros Positivos (Sensibilidade)', fontsize=12)
    ax.set_title('Curva ROC — Random Forest vs. SVM', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    caminho = os.path.join(results_path, 'curva_roc_comparativa.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Figura salva: {caminho}")

    for nome, valor in aucs.items():
        print(f"    AUC {nome}: {valor:.4f}")

    return aucs


def plotar_psd_comparativo(sinais_processados, rotulos, results_path, fs=FS):
    """
    Gera gráfico comparativo da PSD entre condição de repouso e carga cognitiva.
    """
    print("\n  Gerando gráfico de PSD comparativo...")

    sinais_rep = [sinais_processados[i] for i in range(len(rotulos)) if rotulos[i] == 0]
    sinais_cog = [sinais_processados[i] for i in range(len(rotulos)) if rotulos[i] == 1]

    def media_psd(sinais):
        psds = []
        for s in sinais:
            freqs, psd = signal.welch(s, fs=fs, nperseg=fs*2, axis=0)
            psds.append(np.mean(psd, axis=1))
        return freqs, np.mean(psds, axis=0), np.std(psds, axis=0)

    freqs_r, psd_r, std_r = media_psd(sinais_rep)
    freqs_c, psd_c, std_c = media_psd(sinais_cog)

    idx = freqs_r <= 45

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(freqs_r[idx], psd_r[idx], color='steelblue',
                label='Repouso', linewidth=2)
    ax.fill_between(freqs_r[idx],
                    psd_r[idx] - std_r[idx],
                    psd_r[idx] + std_r[idx],
                    alpha=0.2, color='steelblue')
    ax.semilogy(freqs_c[idx], psd_c[idx], color='tomato',
                label='Carga Cognitiva', linewidth=2)
    ax.fill_between(freqs_c[idx],
                    psd_c[idx] - std_c[idx],
                    psd_c[idx] + std_c[idx],
                    alpha=0.2, color='tomato')

    # Marca as bandas de frequência
    cores_bandas = ['#d0e8ff', '#c8f0c8', '#fff3cd', '#ffd6cc', '#e8d5f5']
    for (nome, (low, high)), cor in zip(FREQUENCY_BANDS.items(), cores_bandas):
        ax.axvspan(low, min(high, 45), alpha=0.15, color=cor, label=nome)

    ax.set_xlabel('Frequência (Hz)', fontsize=12)
    ax.set_ylabel('PSD (µV²/Hz)', fontsize=12)
    ax.set_title('Densidade Espectral de Potência — Repouso vs Carga Cognitiva',
                 fontsize=13)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_xlim(0, 45)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    caminho = os.path.join(results_path, 'psd_comparativo.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Figura salva: {caminho}")


def plotar_comparativo_modelos(resultados, results_path):
    """Gera gráfico comparativo de acurácia entre os modelos."""
    nomes = list(resultados.keys())
    acuracias = [resultados[n]['acuracia_media'] for n in nomes]
    erros = [resultados[n]['acuracia_std'] for n in nomes]
    f1s = [resultados[n]['f1_medio'] for n in nomes]

    x = np.arange(len(nomes))
    largura = 0.35

    fig, ax = plt.subplots(figsize=(7, 5))
    barras1 = ax.bar(x - largura/2, acuracias, largura,
                     yerr=erros, capsize=5,
                     label='Acurácia', color='steelblue', alpha=0.85)
    barras2 = ax.bar(x + largura/2, f1s, largura,
                     label='F1-Score', color='tomato', alpha=0.85)

    ax.set_xlabel('Modelo', fontsize=12)
    ax.set_ylabel('Pontuação', fontsize=12)
    ax.set_title('Comparativo de Desempenho dos Classificadores', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(nomes, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    for barra in barras1:
        ax.text(barra.get_x() + barra.get_width()/2,
                barra.get_height() + 0.02,
                f'{barra.get_height():.3f}',
                ha='center', va='bottom', fontsize=10)
    for barra in barras2:
        ax.text(barra.get_x() + barra.get_width()/2,
                barra.get_height() + 0.02,
                f'{barra.get_height():.3f}',
                ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    caminho = os.path.join(results_path, 'comparativo_modelos.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Figura salva: {caminho}")


# =============================================================================
# IMPORTÂNCIA DAS CARACTERÍSTICAS (FEATURE IMPORTANCE)
# =============================================================================

def calcular_feature_importance(resultados, X, y, nomes_features_lista, n_repeats=30):
    """
    Calcula a importância de cada uma das 168 features para cada modelo
    usando Importância por Permutação (Permutation Importance).
    """
    print("\n[ETAPA 6] Calculando importância das características (Permutation Importance)...")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X = np.array(X)
    y = np.array(y)

    importancias_por_modelo = {}

    for nome, res in resultados.items():
        modelo = res['modelo']
        importancias_folds = []

        for treino_idx, teste_idx in cv.split(X, y):
            modelo.fit(X[treino_idx], y[treino_idx])
            resultado_perm = permutation_importance(
                modelo, X[teste_idx], y[teste_idx],
                n_repeats=n_repeats, random_state=42,
                scoring='f1_weighted', n_jobs=-1
            )
            importancias_folds.append(resultado_perm.importances_mean)

        importancia_media = np.mean(importancias_folds, axis=0)
        importancia_std = np.std(importancias_folds, axis=0)

        importancias_por_modelo[nome] = {
            'media': importancia_media,
            'std': importancia_std
        }

        top5_idx = np.argsort(importancia_media)[::-1][:5]
        print(f"    {nome} — Top 5 features mais importantes:")
        for i in top5_idx:
            print(f"      {nomes_features_lista[i]:<30s}  {importancia_media[i]:.5f} ± {importancia_std[i]:.5f}")

    return importancias_por_modelo


def plotar_feature_importance(importancias_por_modelo, nomes_features_lista, results_path, top_n=15):
    """Gera, para cada modelo, um gráfico de barras horizontais com as top_n features mais importantes."""
    for nome, dados in importancias_por_modelo.items():
        media = dados['media']
        std = dados['std']
        idx_ordenado = np.argsort(media)[::-1][:top_n]

        nomes_top = [nomes_features_lista[i] for i in idx_ordenado][::-1]
        valores_top = media[idx_ordenado][::-1]
        erros_top = std[idx_ordenado][::-1]

        cor = 'steelblue' if nome == 'Random Forest' else 'tomato'

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(range(top_n), valores_top, xerr=erros_top, color=cor, alpha=0.85, capsize=3)
        ax.set_yticks(range(top_n))
        ax.set_yticklabels(nomes_top, fontsize=9)
        ax.set_xlabel('Importância por Permutação (queda média em F1-weighted)', fontsize=11)
        ax.set_title(f'Top {top_n} Features Mais Importantes — {nome}', fontsize=13)
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()

        caminho = os.path.join(results_path, f'feature_importance_{nome.replace(" ", "_")}.png')
        plt.savefig(caminho, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Figura salva: {caminho}")


def plotar_comparativo_feature_importance(importancias_por_modelo, nomes_features_lista, results_path, top_n=15):
    """
    Compara a importância das features entre os dois modelos: gera um
    gráfico de dispersão (importância no Modelo A vs. importância no
    Modelo B, feature a feature) e calcula a correlação de Spearman entre
    os dois rankings, além de listar as features presentes no Top-N de
    ambos os modelos simultaneamente.
    """
    nomes_modelos = list(importancias_por_modelo.keys())
    if len(nomes_modelos) != 2:
        return None

    m1, m2 = nomes_modelos
    imp1 = importancias_por_modelo[m1]['media']
    imp2 = importancias_por_modelo[m2]['media']

    correlacao, p_valor = spearmanr(imp1, imp2)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(imp1, imp2, alpha=0.6, color='mediumpurple', edgecolor='white', s=40)
    ax.set_xlabel(f'Importância — {m1}', fontsize=11)
    ax.set_ylabel(f'Importância — {m2}', fontsize=11)
    ax.set_title(f'Correlação entre Rankings de Importância\n(Spearman ρ = {correlacao:.3f}, p = {p_valor:.4f})',
                 fontsize=12)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    caminho = os.path.join(results_path, 'comparativo_feature_importance.png')
    plt.savefig(caminho, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Figura salva: {caminho}")
    print(f"\n    Correlação de Spearman entre rankings ({m1} vs {m2}): rho={correlacao:.4f} (p={p_valor:.4f})")

    top1 = set(np.argsort(imp1)[::-1][:top_n])
    top2 = set(np.argsort(imp2)[::-1][:top_n])
    intersecao = top1 & top2
    nomes_comuns = [nomes_features_lista[i] for i in intersecao]

    print(f"    Features em comum no Top {top_n} de ambos os modelos ({len(nomes_comuns)}):")
    for n in nomes_comuns:
        print(f"      - {n}")

    return {
        'spearman_rho': correlacao,
        'spearman_p': p_valor,
        'features_comuns_topN': nomes_comuns
    }


# =============================================================================
# main
# =============================================================================

if __name__ == "__main__":

    # ETAPA 1 — Carregamento
    sinais, rotulos, participantes = carregar_dados(DATA_PATH)

    if len(sinais) == 0:
        print("\nERRO: Nenhum arquivo encontrado.")
        print(f"Verifique se os arquivos .txt estão na pasta: {DATA_PATH}")
        exit()

    # ETAPA 2 — Pré-processamento
    sinais_processados = preprocessar_todos(sinais)

    # ETAPA 3 — Extração de características
    X = extrair_todas_caracteristicas(sinais_processados)
    y = rotulos

    # ETAPA 4 — Treinamento (ML)
    resultados = treinar_avaliar_modelos(X, y)

    # ETAPA 5 — Avaliação de resultados
    print("\n[ETAPA 5] Gerando figuras e relatórios finais...")

    plotar_psd_comparativo(sinais_processados, rotulos, RESULTS_PATH)
    plotar_comparativo_modelos(resultados, RESULTS_PATH)
    aucs = plotar_curva_roc(resultados, X, y, RESULTS_PATH)

    metricas_extra_por_modelo = {}
    for nome, res in resultados.items():
        y_pred, metricas_extra = gerar_matriz_confusao(res['modelo'], X, y, nome, RESULTS_PATH)
        metricas_extra['auc'] = aucs[nome]
        metricas_extra_por_modelo[nome] = metricas_extra

    #Importância das características (feature importance)
    nomes_feats = nomes_features()
    importancias = calcular_feature_importance(resultados, X, y, nomes_feats)
    plotar_feature_importance(importancias, nomes_feats, RESULTS_PATH)
    comparacao_importancia = plotar_comparativo_feature_importance(importancias, nomes_feats, RESULTS_PATH)

    print("\n" + "=" * 60)
    print("  PROTOCOLO CONCLUÍDO COM SUCESSO")
    print(f"  Resultados salvos em: {RESULTS_PATH}/")
    print("=" * 60)