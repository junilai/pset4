select cod_canton, fecha, servicio_id
from {{ ref('fct_emergencias_canton_dia_servicio') }}
group by cod_canton, fecha, servicio_id
having count(*) > 1
