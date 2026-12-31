// Para probar en tu computador: const BASE = "";
const BASE = "https://huggingface.co/datasets/PanHochon/fred-datos/resolve/main/";
const $ = id => document.getElementById(id);

let enfrentamientos = [];
let info = {};
let predicciones = [];

// Convierte el texto de un CSV en una lista de objetos (como una lista de diccionarios)
function leerCSV(texto) {
    const lineas = texto.trim().split("\n");
    const encabezados = lineas[0].split(",");
    return lineas.slice(1).map(linea => {
        const valores = linea.split(",");
        return Object.fromEntries(encabezados.map((nombre, i) => [nombre, valores[i]]));
    });
}

async function descargarCSV(nombre) {
    const respuesta = await fetch(BASE + nombre)
    if (!respuesta.ok) {
        return [];
    }
    const csv_convertido = await respuesta.text()
    return leerCSV(csv_convertido);
}

function fila(elementos) {
    const tr = document.createElement("tr");

    for (const valor of elementos) {
        const td = document.createElement("td");
        td.textContent = valor;
        tr.appendChild(td);
    }
    return tr;
}

async function cargarDatos() {
    try {

        enfrentamientos = await descargarCSV("enfrentamientos.csv");
        if (enfrentamientos.length === 0) throw new Error ("No se encontró enfrentamientos.csv");

        const respuestaInfo = await fetch(BASE + "info_modelo.json");
        info = await respuestaInfo.json();

        // predicciones.csv puede no existir si no hay próximos partidos
        predicciones = await descargarCSV("predicciones.csv");

        $("info-modelo").textContent =
            `Modelo ${info.tipo}, entrenado con partidos hasta ${info.entrenado_hasta}.`;

        const equipos = [...new Set(enfrentamientos.map(partidos => partidos.local))].sort();
        for (const equipo of equipos) {
            for (const id of ["local", "visitante"]) {
                const opcion = document.createElement("option");   // una opción NUEVA para cada lista
                opcion.value = equipo;
                opcion.textContent = equipo;
                $(id).appendChild(opcion);
            }
        }
        $("visitante").selectedIndex = 1;   // que no empiecen iguales

        mostrarProximos();
    } catch (error) {
        $("info-modelo").innerHTML =
            `<span class="error">⚠️ No se pudieron cargar los datos: ${error.message}</span>`;
        console.error(error);
    }

}

// Sin factoriales: cada término sale del anterior.  P(0) = e^(-λ),  P(k) = P(k-1) · λ / k
function poisson(lambda, maxGoles) {
    const p = [Math.exp(-lambda)];
    for (let k = 1; k < maxGoles; k++) {
        p.push(p[k - 1] * lambda / k);
    }
    return p;
}

// matriz[i][j] = P(local marca i y visitante marca j), normalizada para sumar 1
function matrizMarcadores(lambdaLocal, lambdaVisitante, maxGoles) {
    const pLocal = poisson(lambdaLocal, maxGoles);
    const pVisitante = poisson(lambdaVisitante, maxGoles);
    const matriz = pLocal.map(a => pVisitante.map(b => a * b));   // como np.outer
    const total = matriz.flat().reduce((suma, x) => suma + x, 0);
    return matriz.map(renglon => renglon.map(x => x / total));
}

function resumenMercados(matriz) {
    const marcadores = [];
    for (let i = 0; i < matriz.length; i++) {
        for (let j = 0; j < matriz.length; j++) {
            const p = matriz[i][j];
            marcadores.push({ i, j, p });
        }
    }
    const suma = lista => lista.reduce((total, m) => total + m.p, 0);
    const local = suma(marcadores.filter(m => m.i > m.j));
    const empate = suma(marcadores.filter(m => m.i === m.j));
    const visitante = suma(marcadores.filter(m => m.j > m.i));
    const mas25 = suma(marcadores.filter(m => m.i + m.j >= 3));
    const ambos = suma(marcadores.filter(m => m.i >= 1 && m.j >= 1));

    marcadores.sort((a, b) => b.p - a.p);
    return { local, empate, visitante, mas25, ambos, marcadores: marcadores.slice(0, 5) };
}

const porcentaje = x => (x * 100).toFixed(1) + " %";


function obtenerLambdas(partido, expulsion) {
    let lambdaLocal = Number(partido.lambda_local);
    let lambdaVisitante = Number(partido.lambda_visitante);

    const roja = info.efecto_roja;   // igual que en fred/prediccion.py
    if (expulsion === "local") {
        lambdaLocal *= roja.favor;
        lambdaVisitante *= roja.contra;
    } else if (expulsion === "visitante") {
        lambdaVisitante *= roja.favor;
        lambdaLocal *= roja.contra;
    }
    return {lambdaLocal, lambdaVisitante};
}

function armarMapa(matriz, local, visitante) {
    let mapa = `<tr><th>${local} \\ ${visitante}</th>`;
    for (let j = 0; j < 6; j++) mapa += `<th>${j}</th>`;
    mapa += "</tr>";
    for (let i = 0; i < 6; i++) {
        mapa += `<tr><th>${i}</th>`;
        for (let j = 0; j < 6; j++) {
            mapa += `<td>${(matriz[i][j] * 100).toFixed(1)}</td>`;
        }
        mapa += "</tr>";
    }
    return mapa;
}

function calcular() {
    const local = $("local").value;
    const visitante = $("visitante").value;
    const expulsion = $("expulsion").value;
    const salida = $("resultado");

    if (local === visitante) {
        salida.innerHTML = `<p class="aviso">⚠️ El local y el visitante deben ser distintos.</p>`;
        return;
    }
    const partido = enfrentamientos.find(f => f.local === local && f.visitante === visitante);
    if (!partido) {
        salida.innerHTML = `<p class="aviso">⚠️ No hay datos para ${local} vs ${visitante}.</p>`;
        return;
    }

    const {lambdaLocal, lambdaVisitante} = obtenerLambdas(partido, expulsion)

    const matriz = matrizMarcadores(lambdaLocal, lambdaVisitante, info.max_goles);
    const r = resumenMercados(matriz);

    const mapa = armarMapa(matriz, local, visitante)

    salida.innerHTML = `
        <h3>${local} vs ${visitante}</h3>
        ${expulsion !== "ninguna" ? `<p class="aviso">Escenario: expulsión del ${expulsion}</p>` : ""}
        <p><b>Goles esperados:</b> ${local} ${lambdaLocal.toFixed(2)} | ${visitante} ${lambdaVisitante.toFixed(2)}</p>
        <table>
            <tr><td>Gana ${local}</td><td>${porcentaje(r.local)}</td></tr>
            <tr><td>Empate</td><td>${porcentaje(r.empate)}</td></tr>
            <tr><td>Gana ${visitante}</td><td>${porcentaje(r.visitante)}</td></tr>
            <tr><td>Más de 2.5 goles</td><td>${porcentaje(r.mas25)}</td></tr>
            <tr><td>Ambos marcan</td><td>${porcentaje(r.ambos)}</td></tr>
        </table>
        <p><b>Marcadores más probables:</b>
            ${r.marcadores.map(m => `${m.i}-${m.j} (${porcentaje(m.p)})`).join(", ")}</p>
        <h4>Probabilidad de cada marcador (%)</h4>
        <table>${mapa}</table>`;
}

function mostrarProximos() {
    const cuerpo = document.querySelector("#tabla-partidos tbody");
    if (predicciones.length === 0) {
        cuerpo.innerHTML = `<tr><td colspan="8">Todavía no hay predicciones de próximos partidos.</td></tr>`;
        return;
    }
    cuerpo.innerHTML = "";

    for (const p of predicciones) {
        cuerpo.appendChild(fila([
            p.fecha,
            p.hora,
            p.local,
            p.visitante,
            porcentaje(Number(p.p_local)),
            porcentaje(Number(p.p_empate)),
            porcentaje(Number(p.p_visitante)),
            p.marcador_probable,
        ]));
    }
}

$("calcular").addEventListener("click", calcular);

cargarDatos();