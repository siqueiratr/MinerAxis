import sqlite3

conn = sqlite3.connect("mineracao.db")
cur = conn.cursor()

# Índices nas dimensões
cur.execute('CREATE INDEX IF NOT EXISTS idx_dim_municipio_codigo ON dim_municipio("Município (Código)");')
cur.execute('CREATE INDEX IF NOT EXISTS idx_dim_municipio_uf ON dim_municipio(UF);')
cur.execute('CREATE INDEX IF NOT EXISTS idx_dim_municipio_rgint ON dim_municipio(RGInt_Código);')
cur.execute('CREATE INDEX IF NOT EXISTS idx_dim_municipio_rgim ON dim_municipio(RGIm_Código);')

# Índices nos fatos
cur.execute('CREATE INDEX IF NOT EXISTS idx_pib_codigo_ano ON fato_pib_municipal("Município (Código)", Ano);')
cur.execute('CREATE INDEX IF NOT EXISTS idx_cfem_arrec_codigo_ano ON fato_cfem_arrecadacao("Município (Código)", Ano);')
cur.execute('CREATE INDEX IF NOT EXISTS idx_cfem_arrec_subst ON fato_cfem_arrecadacao(Substância);')

cur.execute('CREATE INDEX IF NOT EXISTS idx_cfem_dist_codigo_ano ON fato_cfem_distribuicao("Município (Código)", Ano);')
cur.execute('CREATE INDEX IF NOT EXISTS idx_cfem_dist_subst ON fato_cfem_distribuicao(Substância);')
cur.execute('CREATE INDEX IF NOT EXISTS idx_cfem_dist_tipo ON fato_cfem_distribuicao(TipoDistribuição);')

# VIEW 1
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_cfem_total_municipio AS
SELECT 
    m."Município (Código)",
    m."Município",
    m.UF,
    a.Ano,
    SUM(a.CFEM_Arrecadado) AS CFEM_Arrecadado_Total,
    SUM(d.CFEM_Distribuido) AS CFEM_Distribuido_Total
FROM dim_municipio m
LEFT JOIN fato_cfem_arrecadacao a
    ON m."Município (Código)" = a."Município (Código)"
LEFT JOIN fato_cfem_distribuicao d
    ON m."Município (Código)" = d."Município (Código)"
    AND a.Ano = d.Ano
GROUP BY 
    m."Município (Código)", m."Município", m.UF, a.Ano;
""")

# VIEW 2
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_dependencia_mineral AS
SELECT
    c."Município (Código)",
    c."Município",
    c.UF,
    c.Ano,
    c.CFEM_Arrecadado_Total,
    p.PIB_Milhoes,
    ROUND(c.CFEM_Arrecadado_Total / p.PIB_Milhoes, 4) AS Dependencia_Mineral
FROM vw_cfem_total_municipio c
LEFT JOIN fato_pib_municipal p
    ON c."Município (Código)" = p."Município (Código)"
    AND c.Ano = p.Ano;
""")

# VIEW 3
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_cfem_por_substancia AS
SELECT
    a."Município (Código)",
    a."Município",
    a.UF,
    a.Ano,
    a.Substância,
    SUM(a.CFEM_Arrecadado) AS CFEM_Arrecadado
FROM fato_cfem_arrecadacao a
GROUP BY 
    a."Município (Código)", a."Município", a.UF, a.Ano, a.Substância;
""")

# VIEW 4
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_cfem_por_tipo_distribuicao AS
SELECT
    d."Município (Código)",
    d."Município",
    d.Ano,
    d.TipoDistribuição,
    d.TipoAfetamento,
    SUM(d.CFEM_Distribuido) AS CFEM_Distribuido
FROM fato_cfem_distribuicao d
GROUP BY
    d."Município (Código)", d."Município", d.Ano, d.TipoDistribuição, d.TipoAfetamento;
""")

# VIEW 5
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_ranking_cfem AS
SELECT
    "Município (Código)",
    "Município",
    UF,
    Ano,
    CFEM_Arrecadado_Total,
    RANK() OVER (PARTITION BY Ano ORDER BY CFEM_Arrecadado_Total DESC) AS Posicao
FROM vw_cfem_total_municipio;
""")

# VIEW 6
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_cfem_por_rgint AS
SELECT
    m.RGInt_Código,
    m.RGInt_Nome,
    a.Ano,
    SUM(a.CFEM_Arrecadado) AS CFEM_Arrecadado
FROM fato_cfem_arrecadacao a
JOIN dim_municipio m
    ON a."Município (Código)" = m."Município (Código)"
GROUP BY
    m.RGInt_Código, m.RGInt_Nome, a.Ano;
""")

# VIEW 7
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_cfem_por_rgim AS
SELECT
    m.RGIm_Código,
    m.RGIm_Nome,
    a.Ano,
    SUM(a.CFEM_Arrecadado) AS CFEM_Arrecadado
FROM fato_cfem_arrecadacao a
JOIN dim_municipio m
    ON a."Município (Código)" = m."Município (Código)"
GROUP BY
    m.RGIm_Código, m.RGIm_Nome, a.Ano;
""")

# VIEW 8
cur.execute("""
CREATE VIEW IF NOT EXISTS vw_dw_mineracao AS
SELECT
    m."Município (Código)",
    m."Município",
    m.UF,
    m.RGInt_Código,
    m.RGInt_Nome,
    m.RGIm_Código,
    m.RGIm_Nome,
    p.Ano,
    p.PIB_Milhoes,
    c.CFEM_Arrecadado_Total,
    c.CFEM_Distribuido_Total,
    ROUND(c.CFEM_Arrecadado_Total / p.PIB_Milhoes, 4) AS Dependencia_Mineral
FROM dim_municipio m
LEFT JOIN fato_pib_municipal p
    ON m."Município (Código)" = p."Município (Código)"
LEFT JOIN vw_cfem_total_municipio c
    ON m."Município (Código)" = c."Município (Código)"
    AND p.Ano = c.Ano;
""")

conn.commit()
conn.close()
