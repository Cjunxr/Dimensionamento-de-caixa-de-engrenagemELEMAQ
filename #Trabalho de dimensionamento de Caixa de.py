from dataclasses import dataclass
from math import pi, tan, radians, sqrt
from typing import List, Tuple


# ============================================================
# PROJETO DE REDUTOR DE ENGRENAGENS
# ============================================================
# O programa faz o pré-dimensionamento do redutor completo
# Cláudio Alberto Castilhano Sampaio Júnior- 222053267
#
# Os resultados servem como apoio para montar o memorial à mão.
# ============================================================


# ============================================================
# 1. DADOS GERAIS DO PROJETO
# ============================================================

POTENCIA_KW = 50.0
POTENCIA_W = POTENCIA_KW * 1000.0

N_MOTOR_RPM = 3600.0
N_SAIDA_RPM = 155.0

ANG_PRESSAO_GRAUS = 20.0
PHI = radians(ANG_PRESSAO_GRAUS)

SIGMA_LEWIS_MPA = 100.0

Z_MIN_PINHAO = 16
REDUCAO_MAX_PAR = 6.0



# 2. DADOS DO MATERIAL DOS EIXOS


SUT_EIXO = 550.0
SY_EIXO = 250.0
FS_EIXO = 2.0

# Fator de confiabilidade para 90%.
# Ajustar se exigir todos os fatores de Marin separados.
FATOR_CONFIABILIDADE = 0.897

SE_LINHA = 0.5 * SUT_EIXO
SE_EIXO = SE_LINHA * FATOR_CONFIABILIDADE

# Fatores de concentração de tensão.
# Devem ser conferidos conforme o Apêndice A do Shigley.
KF_FLEXAO = 2.0
KFS_TORCAO = 1.5


# ============================================================
# 3. DADOS DAS CHAVETAS
# ============================================================

FS_CHAVETA = 2.0

# Valor provisório para o aço UNS G10200 / SAE 1020 estirado a frio.
# Conferir com a tabela.
SY_CHAVETA = 350.0


# ============================================================
# 4. DADOS DOS ROLAMENTOS
# ============================================================

VIDA_HORAS = 5000.0

# Para confiabilidade individual de 90%, normalmente a1 = 1.
# Se considerar confiabilidade combinada para todos os rolamentos,
# esse fator deve ser ajustado depois.
FATOR_A1_ROLAMENTO = 1.0


# ============================================================
# 5. ESCOLHA DO TREM DE ENGRENAGENS
# ============================================================
# Dados escolhidos para obter:
# i_total = 3600 / 155 = 23,225806
#
# i1 = 96 / 20 = 4,8
# i2 = 150 / 31 = 4,838710
# i_total = i1 * i2 = 23,225806

N2 = 20
N3 = 96

N4 = 31
N5 = 150


# ============================================================
# 6. VALORES PADRONIZADOS
# ============================================================

MODULOS_NORMALIZADOS = [
    1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0,
    6.0, 8.0, 10.0, 12.0, 16.0, 20.0
]

DIAMETROS_PADRONIZADOS = [
    10, 12, 15, 17, 20, 22, 25, 28, 30, 32, 35, 38,
    40, 42, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100
]


# ============================================================
# 7. FUNÇÕES AUXILIARES
# ============================================================

def torque_nmm(p_kw: float, n_rpm: float) -> float:
    """
    Calcula o torque transmitido no eixo.

    Entrada:
    p_kw  -> potência em kW
    n_rpm -> rotação em rpm

    Saída:
    torque em N.mm
    """
    return 9550.0 * p_kw / n_rpm * 1000.0


def fator_kv_retificado(v: float) -> float:
    """
    Calcula o fator dinâmico Kv para engrenagens retificadas.

    A velocidade periférica deve estar em m/s.
    """
    return sqrt((5.56 + sqrt(v)) / 5.56)


def lewis_y(z: int) -> float:
    """
    Retorna o fator de forma de Lewis para o número de dentes informado.

    Os valores são aproximados e interpolados. Conferir o valor final de Y
    com a tabela usada em aula antes de passar o memorial a limpo.
    """

    tabela = {
        16: 0.296,
        17: 0.303,
        18: 0.309,
        19: 0.314,
        20: 0.322,
        21: 0.328,
        22: 0.331,
        24: 0.337,
        26: 0.346,
        28: 0.353,
        30: 0.359,
        34: 0.371,
        38: 0.384,
        43: 0.397,
        50: 0.409,
        60: 0.422,
        75: 0.435,
        100: 0.447,
        150: 0.460,
        300: 0.472
    }

    if z in tabela:
        return tabela[z]

    dentes = sorted(tabela.keys())

    if z <= dentes[0]:
        return tabela[dentes[0]]

    if z >= dentes[-1]:
        return tabela[dentes[-1]]

    for i in range(len(dentes) - 1):
        z1 = dentes[i]
        z2 = dentes[i + 1]

        if z1 <= z <= z2:
            y1 = tabela[z1]
            y2 = tabela[z2]
            return y1 + (y2 - y1) * (z - z1) / (z2 - z1)

    raise ValueError("Não foi possível interpolar o fator de Lewis.")


def arredondar_para_padrao(valor: float, lista_padrao: List[float]) -> float:
    """
    Arredonda o valor calculado para o próximo valor padronizado maior.
    """
    for item in lista_padrao:
        if item >= valor:
            return item

    return lista_padrao[-1]


# ============================================================
# 8. DIMENSIONAMENTO DAS ENGRENAGENS
# ============================================================

@dataclass
class GearPair:
    nome: str
    z_pinhao: int
    z_coroa: int
    modulo: float
    n_pinhao_rpm: float
    torque_pinhao_nmm: float
    y: float
    kv: float
    dp_pinhao: float
    dp_coroa: float
    largura_calculada: float
    largura_adotada: float
    largura_min: float
    largura_max: float
    velocidade: float
    ft: float
    fr: float
    reducao: float


def dimensionar_par_engrenagem(
    nome: str,
    z_pinhao: int,
    z_coroa: int,
    n_pinhao_rpm: float,
    torque_pinhao_nmm: float
) -> GearPair:
    """
    Dimensiona um par de engrenagens cilíndricas de dentes retos.

    O módulo é escolhido a partir da lista de módulos normalizados.
    Para cada módulo, o programa verifica a largura de face necessária
    e compara com o intervalo permitido pelo enunciado.
    """

    reducao = z_coroa / z_pinhao

    if z_pinhao < Z_MIN_PINHAO:
        raise ValueError(f"{nome}: o pinhão possui menos que {Z_MIN_PINHAO} dentes.")

    if reducao > REDUCAO_MAX_PAR:
        raise ValueError(f"{nome}: a redução do par ultrapassa o limite permitido.")

    y = lewis_y(z_pinhao)

    for m in MODULOS_NORMALIZADOS:
        dp_pinhao = m * z_pinhao
        dp_coroa = m * z_coroa

        velocidade = pi * dp_pinhao * n_pinhao_rpm / 60000.0

        ft = 2.0 * torque_pinhao_nmm / dp_pinhao
        fr = ft * tan(PHI)

        kv = fator_kv_retificado(velocidade)

        largura_calc = kv * ft / (SIGMA_LEWIS_MPA * m * y)

        passo_circular = pi * m
        largura_min = 3.0 * passo_circular
        largura_max = 5.0 * passo_circular

        largura_adotada = max(largura_calc, largura_min)

        if largura_adotada <= largura_max:
            return GearPair(
                nome=nome,
                z_pinhao=z_pinhao,
                z_coroa=z_coroa,
                modulo=m,
                n_pinhao_rpm=n_pinhao_rpm,
                torque_pinhao_nmm=torque_pinhao_nmm,
                y=y,
                kv=kv,
                dp_pinhao=dp_pinhao,
                dp_coroa=dp_coroa,
                largura_calculada=largura_calc,
                largura_adotada=largura_adotada,
                largura_min=largura_min,
                largura_max=largura_max,
                velocidade=velocidade,
                ft=ft,
                fr=fr,
                reducao=reducao
            )

    raise ValueError(f"{nome}: nenhum módulo normalizado atendeu aos critérios.")


# ============================================================
# 9. BUSCA DE COMBINAÇÕES DE DENTES
# ============================================================

def buscar_combinacoes_dentes(top: int = 10):
    """
    Procura combinações possíveis para os dois pares de engrenagens.

    A função testa diferentes números de dentes e lista as opções que
    mais se aproximam da redução total desejada.
    """

    alvo = N_MOTOR_RPM / N_SAIDA_RPM
    pares = []

    for zp in range(16, 61):
        for zg in range(zp + 1, 181):
            r = zg / zp

            if r <= REDUCAO_MAX_PAR:
                pares.append((zp, zg, r))

    solucoes = []

    for p1 in pares:
        for p2 in pares:
            i1 = p1[2]
            i2 = p2[2]

            if i1 > i2:
                continue

            itotal = i1 * i2
            erro = abs(itotal - alvo) / alvo

            soma_dentes = p1[0] + p1[1] + p2[0] + p2[1]
            desbalanceamento = abs(i2 - i1)

            solucoes.append((erro, soma_dentes, desbalanceamento, p1, p2, itotal))

    solucoes.sort(key=lambda x: (x[0], x[2], x[1]))

    print("\n=== MELHORES COMBINAÇÕES DE DENTES ===")
    print(f"Redução alvo = {alvo:.6f}\n")

    for i, sol in enumerate(solucoes[:top], 1):
        erro, soma, desb, p1, p2, itotal = sol

        print(
            f"{i:02d}) "
            f"N2={p1[0]}, N3={p1[1]} | "
            f"N4={p2[0]}, N5={p2[1]} | "
            f"i={itotal:.6f} | "
            f"n_saida={N_MOTOR_RPM / itotal:.3f} rpm | "
            f"erro={erro * 100:.4f}%"
        )


# ============================================================
# 10. MODELAGEM DOS EIXOS
# ============================================================

@dataclass
class Load:
    nome: str
    x: float
    fv: float
    fh: float


@dataclass
class Shaft:
    nome: str
    comprimento: float
    cargas: List[Load]
    torque_nmm: float
    rpm: float


def reacoes_viga_simples(
    cargas: List[Load],
    comprimento: float,
    componente: str
) -> Tuple[float, float]:
    """
    Calcula as reações nos apoios de uma viga simplesmente apoiada.

    A viga representa o eixo e as cargas representam os esforços
    aplicados pelas engrenagens.
    """

    soma_f = 0.0
    soma_m_a = 0.0

    for carga in cargas:
        f = carga.fv if componente == "v" else carga.fh
        soma_f += f
        soma_m_a += f * carga.x

    rb = -soma_m_a / comprimento
    ra = -soma_f - rb

    return ra, rb


def momento_em_x(
    cargas: List[Load],
    ra: float,
    x: float,
    componente: str
) -> float:
    """
    Calcula o momento fletor em uma posição x do eixo.
    """

    momento = ra * x

    for carga in cargas:
        f = carga.fv if componente == "v" else carga.fh

        if carga.x <= x:
            momento += f * (x - carga.x)

    return momento


def analisar_eixo(eixo: Shaft):
    """
    Calcula reações, momentos fletores e cargas resultantes nos rolamentos.
    """

    ra_v, rb_v = reacoes_viga_simples(eixo.cargas, eixo.comprimento, "v")
    ra_h, rb_h = reacoes_viga_simples(eixo.cargas, eixo.comprimento, "h")

    pontos = [0.0, eixo.comprimento]
    pontos += [c.x for c in eixo.cargas]

    resultados = []

    for x in sorted(set(pontos)):
        mv = momento_em_x(eixo.cargas, ra_v, x, "v")
        mh = momento_em_x(eixo.cargas, ra_h, x, "h")
        mres = sqrt(mv**2 + mh**2)

        resultados.append((x, mv, mh, mres))

    mmax = max(resultados, key=lambda item: item[3])

    carga_rol_a = sqrt(ra_v**2 + ra_h**2)
    carga_rol_b = sqrt(rb_v**2 + rb_h**2)

    return {
        "ra_v": ra_v,
        "rb_v": rb_v,
        "ra_h": ra_h,
        "rb_h": rb_h,
        "carga_rol_a": carga_rol_a,
        "carga_rol_b": carga_rol_b,
        "momentos": resultados,
        "mmax": mmax
    }


# ============================================================
# 11. DIMENSIONAMENTO DOS EIXOS
# ============================================================

def diametro_goodman(
    ma_nmm: float,
    tm_nmm: float,
    kf: float = KF_FLEXAO,
    kfs: float = KFS_TORCAO,
    se: float = SE_EIXO,
    sut: float = SUT_EIXO,
    n_seg: float = FS_EIXO
) -> float:
    """
    Calcula o diâmetro mínimo pelo critério de Goodman modificado.

    Hipóteses:
    - flexão alternada;
    - torção média;
    - momento médio nulo;
    - torção alternada nula.
    """

    ma = ma_nmm
    mm = 0.0
    ta = 0.0
    tm = tm_nmm

    termo_alternado = (1.0 / se) * sqrt(
        4.0 * (kf * ma)**2 + 3.0 * (kfs * ta)**2
    )

    termo_medio = (1.0 / sut) * sqrt(
        4.0 * (kf * mm)**2 + 3.0 * (kfs * tm)**2
    )

    d = ((16.0 * n_seg / pi) * (termo_alternado + termo_medio)) ** (1.0 / 3.0)

    return d


def diametro_escoamento(
    m_nmm: float,
    t_nmm: float,
    kf: float = KF_FLEXAO,
    kfs: float = KFS_TORCAO,
    sy: float = SY_EIXO,
    n_seg: float = FS_EIXO
) -> float:
    """
    Calcula o diâmetro mínimo para evitar escoamento estático.

    A verificação usa uma aproximação por von Mises,
    combinando flexão e torção.
    """

    a = 32.0 * kf * m_nmm / pi
    b = 16.0 * kfs * t_nmm / pi

    d = ((n_seg / sy) * sqrt(a**2 + 3.0 * b**2)) ** (1.0 / 3.0)

    return d


# ============================================================
# 12. DIMENSIONAMENTO DAS CHAVETAS
# ============================================================

def dimensao_chaveta_aproximada(d_eixo: float) -> Tuple[float, float]:
    """
    Seleciona uma dimensão aproximada de chaveta pelo diâmetro do eixo.

    A tabela abaixo é usada para pré-dimensionamento.
    Antes de finalizar, conferir com a tabela 7-6 do Shigley.
    """

    tabela = [
        (10, 12, 4, 4),
        (12, 17, 5, 5),
        (17, 22, 6, 6),
        (22, 30, 8, 7),
        (30, 38, 10, 8),
        (38, 44, 12, 8),
        (44, 50, 14, 9),
        (50, 58, 16, 10),
        (58, 65, 18, 11),
        (65, 75, 20, 12),
        (75, 85, 22, 14),
        (85, 95, 25, 14),
        (95, 110, 28, 16),
    ]

    for dmin, dmax, w, h in tabela:
        if dmin <= d_eixo < dmax:
            return float(w), float(h)

    return 28.0, 16.0


def comprimento_chaveta(
    torque_nmm: float,
    d_eixo: float,
    w: float,
    h: float,
    sy_chaveta: float = SY_CHAVETA,
    n_seg: float = FS_CHAVETA
) -> Tuple[float, float, float]:
    """
    Calcula o comprimento mínimo da chaveta por cisalhamento e esmagamento.
    """

    ssy = 0.577 * sy_chaveta

    tau_adm = ssy / n_seg
    sigma_adm = sy_chaveta / n_seg

    l_cisalhamento = 2.0 * torque_nmm / (d_eixo * w * tau_adm)
    l_esmagamento = 4.0 * torque_nmm / (d_eixo * h * sigma_adm)

    l_min = max(l_cisalhamento, l_esmagamento)

    return l_min, l_cisalhamento, l_esmagamento


# ============================================================
# 13. DIMENSIONAMENTO DOS ROLAMENTOS
# ============================================================

def capacidade_dinamica_rolamento(
    carga_radial_n: float,
    rpm: float,
    vida_horas: float = VIDA_HORAS,
    a1: float = FATOR_A1_ROLAMENTO
) -> float:
    """
    Calcula a capacidade dinâmica básica mínima C10 do rolamento.

    Para rolamentos de esferas:
    L10 = (C/P)^3

    A vida é calculada em milhões de revoluções.
    """

    vida_milhoes_rev = 60.0 * rpm * vida_horas / 1e6

    c_req = carga_radial_n * ((vida_milhoes_rev / a1) ** (1.0 / 3.0))

    return c_req


# ============================================================
# 14. IMPRESSÃO DOS RESULTADOS
# ============================================================

def imprimir_par(par: GearPair):
    """
    Exibe os resultados de um par de engrenagens.
    """

    print(f"\n=== {par.nome} ===")
    print(f"Pinhão: {par.z_pinhao} dentes")
    print(f"Coroa: {par.z_coroa} dentes")
    print(f"Redução do par: {par.reducao:.6f}")
    print(f"Módulo adotado: m = {par.modulo:.2f} mm")
    print(f"Diâmetro primitivo do pinhão: {par.dp_pinhao:.2f} mm")
    print(f"Diâmetro primitivo da coroa: {par.dp_coroa:.2f} mm")
    print(f"Rotação do pinhão: {par.n_pinhao_rpm:.2f} rpm")
    print(f"Velocidade periférica: {par.velocidade:.3f} m/s")
    print(f"Kv: {par.kv:.3f}")
    print(f"Y Lewis: {par.y:.3f}")
    print(f"Força tangencial Ft: {par.ft:.2f} N")
    print(f"Força radial Fr: {par.fr:.2f} N")
    print(f"Largura calculada por Lewis: {par.largura_calculada:.2f} mm")
    print(f"Intervalo permitido: {par.largura_min:.2f} <= b <= {par.largura_max:.2f} mm")
    print(f"Largura final adotada: b = {par.largura_adotada:.2f} mm")


def imprimir_eixo(eixo: Shaft, analise: dict, d_adotado_minimo: float = 0.0):
    """
    Exibe os resultados principais de um eixo.

    O parâmetro d_adotado_minimo permite forçar um diâmetro final maior
    para atender chavetas, rolamentos ou facilitar a montagem.
    """

    x_mmax, mv, mh, mres = analise["mmax"]

    d_goodman = diametro_goodman(mres, eixo.torque_nmm)
    d_yield = diametro_escoamento(mres, eixo.torque_nmm)

    d_min = max(d_goodman, d_yield)
    d_padrao = arredondar_para_padrao(d_min, DIAMETROS_PADRONIZADOS)
    d_final = max(d_padrao, d_adotado_minimo)

    print(f"\n=== EIXO {eixo.nome} ===")
    print(f"Rotação: {eixo.rpm:.2f} rpm")
    print(f"Torque transmitido: {eixo.torque_nmm / 1000:.2f} N.m")
    print(f"Comprimento adotado: {eixo.comprimento:.2f} mm")

    print("\nReações:")
    print(f"RA vertical = {analise['ra_v']:.2f} N")
    print(f"RB vertical = {analise['rb_v']:.2f} N")
    print(f"RA horizontal = {analise['ra_h']:.2f} N")
    print(f"RB horizontal = {analise['rb_h']:.2f} N")

    print("\nCargas radiais nos rolamentos:")
    print(f"Rolamento A: {analise['carga_rol_a']:.2f} N")
    print(f"Rolamento B: {analise['carga_rol_b']:.2f} N")

    print("\nMomento fletor máximo:")
    print(f"x = {x_mmax:.2f} mm")
    print(f"Mv = {mv:.2f} N.mm")
    print(f"Mh = {mh:.2f} N.mm")
    print(f"Mres = {mres:.2f} N.mm")

    print("\nDiâmetros calculados:")
    print(f"d Goodman = {d_goodman:.2f} mm")
    print(f"d escoamento = {d_yield:.2f} mm")
    print(f"d mínimo = {d_min:.2f} mm")
    print(f"d padronizado = {d_padrao:.2f} mm")
    print(f"d final adotado = {d_final:.2f} mm")

    carga_equiv = max(analise["carga_rol_a"], analise["carga_rol_b"])
    c_req = capacidade_dinamica_rolamento(carga_equiv, eixo.rpm)

    print("\nRolamento:")
    print(f"Carga radial usada: {carga_equiv:.2f} N")
    print(f"C10 mínimo requerido: {c_req / 1000:.2f} kN")
    print(f"Selecionar rolamento com d interno >= {d_final:.2f} mm")
    print(f"Selecionar rolamento com C10 >= {c_req / 1000:.2f} kN")

    return d_final


# ============================================================
# 15. ROTINA PRINCIPAL
# ============================================================

def main():
    print("============================================")
    print("DIMENSIONAMENTO DO REDUTOR DE ENGRENAGENS")
    print("============================================")

    i_alvo = N_MOTOR_RPM / N_SAIDA_RPM

    i1 = N3 / N2
    i2 = N5 / N4
    itotal = i1 * i2

    n_intermediario = N_MOTOR_RPM / i1
    n_saida_calc = N_MOTOR_RPM / itotal

    print(f"\nRedução alvo: {i_alvo:.6f}")
    print(f"Redução escolhida: {itotal:.6f}")
    print(f"Erro relativo: {abs(itotal - i_alvo) / i_alvo * 100:.4f}%")
    print(f"Rotação intermediária: {n_intermediario:.2f} rpm")
    print(f"Rotação de saída calculada: {n_saida_calc:.2f} rpm")

    # Para procurar outras opções de dentes, descomente a linha abaixo.
    # buscar_combinacoes_dentes(top=15)

    t1 = torque_nmm(POTENCIA_KW, N_MOTOR_RPM)
    t2 = torque_nmm(POTENCIA_KW, n_intermediario)
    t3 = torque_nmm(POTENCIA_KW, n_saida_calc)

    par1 = dimensionar_par_engrenagem(
        nome="1º PAR - N2/N3",
        z_pinhao=N2,
        z_coroa=N3,
        n_pinhao_rpm=N_MOTOR_RPM,
        torque_pinhao_nmm=t1
    )

    par2 = dimensionar_par_engrenagem(
        nome="2º PAR - N4/N5",
        z_pinhao=N4,
        z_coroa=N5,
        n_pinhao_rpm=n_intermediario,
        torque_pinhao_nmm=t2
    )

    # Larguras finais adotadas no projeto.
    # b1 e b2 foram arredondadas para valores mais práticos e para
    # garantir espaço suficiente para as chavetas.
    b1 = 40.0
    b2 = 70.0

    par1.largura_adotada = b1
    par2.largura_adotada = b2

    imprimir_par(par1)
    imprimir_par(par2)

    # --------------------------------------------------------
    # Layout inicial dos eixos
    # --------------------------------------------------------
    # As posições abaixo definem um arranjo preliminar para o redutor.
    # Elas podem ser ajustadas depois para melhorar o desenho.
    #
    # Critérios respeitados:
    # - distância mínima entre engrenagem e mancal;
    # - distância mínima entre engrenagens no mesmo eixo;
    # - espaço para chavetas, ressaltos e rolamentos.
    # --------------------------------------------------------

    folga = 10.0

    # Eixo A: eixo de entrada, contendo o pinhão N2.
    x_n2 = folga + b1 / 2.0
    l_eixo_a = x_n2 + b1 / 2.0 + folga + 50.0

    eixo_a = Shaft(
        nome="A - entrada",
        comprimento=l_eixo_a,
        rpm=N_MOTOR_RPM,
        torque_nmm=t1,
        cargas=[
            Load("N2", x_n2, fv=-par1.fr, fh=-par1.ft)
        ]
    )

    # Eixo B: eixo intermediário, contendo a coroa N3 e o pinhão N4.
    x_n3 = folga + b1 / 2.0
    x_n4 = x_n3 + b1 / 2.0 + folga + b2 / 2.0
    l_eixo_b = x_n4 + b2 / 2.0 + folga

    eixo_b = Shaft(
        nome="B - intermediário",
        comprimento=l_eixo_b,
        rpm=n_intermediario,
        torque_nmm=t2,
        cargas=[
            Load("N3", x_n3, fv=par1.fr, fh=par1.ft),
            Load("N4", x_n4, fv=-par2.fr, fh=-par2.ft)
        ]
    )

    # Eixo C: eixo de saída, contendo a coroa N5.
    x_n5 = folga + b2 / 2.0
    l_eixo_c = x_n5 + b2 / 2.0 + folga + 50.0

    eixo_c = Shaft(
        nome="C - saída",
        comprimento=l_eixo_c,
        rpm=n_saida_calc,
        torque_nmm=t3,
        cargas=[
            Load("N5", x_n5, fv=par2.fr, fh=par2.ft)
        ]
    )

    analise_a = analisar_eixo(eixo_a)
    analise_b = analisar_eixo(eixo_b)
    analise_c = analisar_eixo(eixo_c)

    # Diâmetros finais mínimos adotados:
    # A: 30 mm, para facilitar seleção de rolamento e chaveta;
    # B: 45 mm, conforme cálculo e padronização;
    # C: 80 mm, para a chaveta da engrenagem N5 atender.
    d_a = imprimir_eixo(eixo_a, analise_a, d_adotado_minimo=30.0)
    d_b = imprimir_eixo(eixo_b, analise_b, d_adotado_minimo=45.0)
    d_c = imprimir_eixo(eixo_c, analise_c, d_adotado_minimo=80.0)

    # --------------------------------------------------------
    # Dimensionamento das chavetas
    # --------------------------------------------------------

    print("\n=== CHAVETAS ===")

    chavetas = [
        ("N2", d_a, t1, b1),
        ("N3", d_b, t2, b1),
        ("N4", d_b, t2, b2),
        ("N5", d_c, t3, b2),
    ]

    for nome, d_eixo, torque, largura_eng in chavetas:
        w, h = dimensao_chaveta_aproximada(d_eixo)
        l_min, l_cis, l_esm = comprimento_chaveta(torque, d_eixo, w, h)

        print(f"\nChaveta da engrenagem {nome}:")
        print(f"Diâmetro do eixo: {d_eixo:.2f} mm")
        print(f"w = {w:.2f} mm")
        print(f"h = {h:.2f} mm")
        print(f"L por cisalhamento = {l_cis:.2f} mm")
        print(f"L por esmagamento = {l_esm:.2f} mm")
        print(f"L mínima = {l_min:.2f} mm")
        print(f"Largura da engrenagem disponível = {largura_eng:.2f} mm")

        if l_min <= largura_eng:
            print("Situação: comprimento da chaveta atende.")
        else:
            print("Situação: comprimento insuficiente. É necessário rever o dimensionamento.")

    print("\n============================================")
    print("FIM DO DIMENSIONAMENTO")
    print("============================================")


if __name__ == "__main__":
    main()