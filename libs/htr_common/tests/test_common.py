"""Testes da biblioteca compartilhada (rodam sem GPU e sem modelos).

    python -m pytest libs/htr_common/tests
"""

from __future__ import annotations

import json
import textwrap

import numpy as np
import pytest

from htr_common.contract import LineRecord, PageOutput, TokenProb, line_id, page_id_for
from htr_common.geometry import crop_polygon, normalize_polygon, order_lines, simplify_polygon_dp
from htr_common.jobs import STAGE_DETECTED, STAGE_FAILED, STAGE_TRANSCRIBED, MemoryJobStore
from htr_common.messages import LinesReady


def test_crop_polygon_pinta_fora_do_poligono_de_branco():
    image = np.zeros((100, 100, 3), dtype=np.uint8)  # tudo preto
    triangle = np.array([[10, 10], [60, 10], [10, 60]])
    crop = crop_polygon(image, triangle)
    assert crop.shape[:2] == (51, 51)
    assert (crop[2, 2] == 0).all()  # dentro do triângulo: original (preto)
    assert (crop[-1, -1] == 255).all()  # fora: branco


def test_crop_polygon_tolera_pontos_fora_da_imagem():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    crop = crop_polygon(image, np.array([[-10, -10], [80, -5], [80, 80], [-5, 80]]))
    assert crop.shape[:2] == (50, 50)


def test_normalize_polygon_limita_entre_0_e_1():
    assert normalize_polygon([(0, 0), (200, 50), (-5, 120)], 100, 100) == [0.0, 0.0, 1.0, 0.5, 0.0, 1.0]


def test_simplify_polygon_dp_reduz_pontos_colineares():
    square_with_extra = np.array([[0, 0], [50, 0], [100, 0], [100, 100], [0, 100]])
    assert len(simplify_polygon_dp(square_with_extra, 0.01)) == 4


def _line(x, y, w=100):
    return {"x": x, "y": y, "w": w}


def test_order_lines_pagina_simples_ordena_de_cima_para_baixo():
    lines = [_line(10, 300), _line(10, 100), _line(10, 200)]
    assert [ln["y"] for ln in order_lines(lines, 1000)] == [100, 200, 300]


def test_order_lines_pagina_dupla_le_esquerda_depois_direita():
    left = [_line(50, y) for y in (400, 100, 300, 200)]
    right = [_line(700, y) for y in (150, 50, 250, 350)]
    ordered = order_lines(left + right, 1000)
    assert [ln["x"] for ln in ordered] == [50] * 4 + [700] * 4
    assert [ln["y"] for ln in ordered] == [100, 200, 300, 400, 50, 150, 250, 350]


def test_contract_nomes_que_o_site_espera(tmp_path):
    assert line_id(7) == "linha_recortada_007"
    assert page_id_for("x/Livro_pagina_001.jpg") == "Livro_pagina_001"
    page = PageOutput(tmp_path, "pag").ensure()
    assert page.visual_path.name == "resultado_visual_poligonos.jpg"
    assert page.coords_path.name == "coordenadas.json"
    assert page.line_path("linha_recortada_001").name == "linha_recortada_001.png"


def test_contract_roundtrip_coordenadas_json(tmp_path):
    page = PageOutput(tmp_path, "pag")
    page.write_records({
        "linha_recortada_001": LineRecord([[1, 2], [3, 4]], "Câmara", 0.9, [TokenProb("Câ", 0.8)]),
    })
    raw = json.loads(page.coords_path.read_text(encoding="utf-8"))
    assert raw == {
        "linha_recortada_001": {
            "coordenadas_globais_dp": [[1, 2], [3, 4]],
            "texto_previsto": "Câmara",
            "confianca_frase": 0.9,
            "detalhes_tokens": [{"token": "Câ", "prob": 0.8}],
        }
    }
    assert page.read_records()["linha_recortada_001"].detalhes_tokens[0].token == "Câ"
    assert not list(page.dir.glob(".coordenadas.*"))  # sem temporários sobrando


def test_memory_job_store_status():
    jobs = MemoryJobStore()
    jobs.create("j", ["a", "b"])
    assert jobs.get("j")["status"] == "pending"
    jobs.mark("j", "a", STAGE_DETECTED, "a detectada")
    assert jobs.get("j")["status"] == "processing"
    jobs.mark("j", "a", STAGE_TRANSCRIBED)
    jobs.mark("j", "b", STAGE_FAILED)
    job = jobs.get("j")
    assert job["status"] == "done" and job["failed"] == 1 and job["log"] == ["a detectada"]


def test_messages_ignoram_campos_desconhecidos():
    msg = LinesReady.from_dict({"job_id": "j", "page_id": "p", "output_dir": "/o", "line_ids": ["l1"], "extra": 1})
    assert msg.to_dict() == {"job_id": "j", "page_id": "p", "output_dir": "/o", "line_ids": ["l1"]}


def test_parse_page_xml(tmp_path):
    pytest.importorskip("lxml")
    from htr_common.pagexml import find_image_for_xml, parse_page_xml

    (tmp_path / "page").mkdir()
    xml = tmp_path / "page" / "doc.xml"
    xml.write_text(textwrap.dedent("""\
        <PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15">
          <Page imageFilename="doc.jpg" imageWidth="200" imageHeight="100">
            <TextRegion><TextLine>
              <Coords points="0,0 100,0 100,20 0,20"/>
              <TextEquiv><Unicode>Ata da sessão</Unicode></TextEquiv>
            </TextLine></TextRegion>
          </Page>
        </PcGts>"""), encoding="utf-8")
    (tmp_path / "doc.jpg").write_bytes(b"")
    page = parse_page_xml(xml)
    assert (page.width, page.height) == (200.0, 100.0)
    assert page.lines[0].text == "Ata da sessão" and page.lines[0].points.shape == (4, 2)
    assert find_image_for_xml(xml) == tmp_path / "doc.jpg"
