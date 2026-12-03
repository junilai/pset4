from datetime import datetime
from unittest.mock import Mock

import pandas as pd
import pytest
from snowflake.connector.errors import InterfaceError, OperationalError

from src.io_snowflake import escribir_dataframe, leer_dataframe


def test_lectura_reintenta_descarga_sin_reusar_cursor(monkeypatch):
    primera, segunda = Mock(), Mock()
    primera.cursor.return_value.fetch_pandas_all.side_effect = InterfaceError(
        msg="Failed to communicate with Snowflake to get chunk data", errno=252005
    )
    segunda.cursor.return_value.fetch_pandas_all.return_value = pd.DataFrame({"FECHA": ["2026-07-01"]})
    conexion = Mock(side_effect=[primera, segunda])
    monkeypatch.setattr("src.io_snowflake.sleep", lambda _: None)

    salida = leer_dataframe(conexion, "SELECT FECHA FROM LOTES")

    assert salida.fecha.iloc[0] == pd.Timestamp("2026-07-01")
    primera.close.assert_called_once()
    segunda.close.assert_called_once()


def test_escritura_reemplaza_put_con_insert_solo_por_desfase(monkeypatch):
    con = Mock()
    fallo = Mock(side_effect=OperationalError(msg="Failed to upload files: RequestTimeTooSkewed"))
    monkeypatch.setattr("snowflake.connector.pandas_tools.write_pandas", fallo)
    stamp = pd.Timestamp("2026-07-03T03:04:05")
    df = pd.DataFrame({"TS": [stamp] * 501, "VALOR": [None] * 501})

    escribir_dataframe(con, df, "MONITOREO", use_logical_type=True)

    envios = con.cursor.return_value.executemany.call_args_list
    assert [len(llamada.args[1]) for llamada in envios] == [500, 1]
    assert envios[0].args[1][0] == (datetime(2026, 7, 3, 3, 4, 5), None)
    con.commit.assert_called_once()

    fallo.side_effect = OperationalError(msg="Error durante COPY INTO")
    with pytest.raises(OperationalError, match="COPY INTO"):
        escribir_dataframe(con, df, "MONITOREO")
    assert con.cursor.return_value.executemany.call_count == 2
