/**
 * Client-side CCSDS 508.0-B-1 CDM Parser, Foster 2D Pc Polar Quadrature,
 * Clohessy-Wiltshire Avoidance Burn Optimizer, and Tsiolkovsky Propellant Math.
 * Mirrors core/cdm_engine.py so GitHub Pages runs 100% live without a backend.
 */

const MU_EARTH_M3_S2 = 3.986004418e14
const G0_M_S2 = 9.80665

export interface CdmObjectState {
  name: string
  designator: string
  rEciM: [number, number, number]
  vEciMS: [number, number, number]
  covRtn: number[][] // 3x3
}

export interface CdmEvent {
  messageId: string
  tcaUtc: string
  missDistanceM: number
  relPosRtnM: [number, number, number]
  relVelRtnMS: [number, number, number]
  object1: CdmObjectState
  object2: CdmObjectState
}

export interface FosterResult {
  pc: number
  bPlaneMissM: [number, number]
  bPlaneMissMagM: number
  mahalanobisSigma: number
  sigmaMajorM: number
  sigmaMinorM: number
  ellipseAngleDeg: number
}

export interface TradeCurvePoint {
  leadHours: number
  requiredDvMS: number
  burnDirection: string
  propellantKg: number
  postBurnPc: number
  postBurnMissM: number
}

export interface ManeuverPlanResult {
  messageId: string
  tcaUtc: string
  object1Name: string
  object2Name: string
  missDistanceM: number
  pcTarget: number
  baseline: FosterResult
  maneuverRequired: boolean
  recommendedBurn: TradeCurvePoint & { propellantSavingsVs1hPct: number }
  tradeCurve: TradeCurvePoint[]
  event: CdmEvent
}

export const SAMPLE_CDMS: { label: string; filename: string; content: string }[] = [
  {
    label: 'ISS (25544) vs COSMOS 2251 DEB — High Risk (215 m)',
    filename: 'iss_debris_high_risk.cdm',
    content: `CCSDS_CDM_VERS = 1.0
CREATION_DATE = 2026-12-11T12:00:00.000Z
ORIGINATOR = 18SPCS
MESSAGE_ID = CDM-ISS-COSMOS-20261211-001
TCA = 2026-12-12T14:22:18.410Z
MISS_DISTANCE = 215.4 [m]
RELATIVE_POSITION_R = 42.0 [m]
RELATIVE_POSITION_T = 185.2 [m]
RELATIVE_POSITION_N = -101.5 [m]
RELATIVE_VELOCITY_R = -12.4 [m/s]
RELATIVE_VELOCITY_T = -13820.5 [m/s]
RELATIVE_VELOCITY_N = 3120.8 [m/s]

OBJECT = OBJECT1
OBJECT_DESIGNATOR = 25544
OBJECT_NAME = ISS (ZARYA)
X = 4125.432 [km]
Y = -5120.118 [km]
Z = 1890.441 [km]
X_DOT = 5.412 [km/s]
Y_DOT = 3.814 [km/s]
Z_DOT = -3.912 [km/s]
CR_R = 84.0 [m**2]
CT_R = -12.5 [m**2]
CT_T = 1850.0 [m**2]
CN_R = 4.2 [m**2]
CN_T = -18.0 [m**2]
CN_N = 62.0 [m**2]

OBJECT = OBJECT2
OBJECT_DESIGNATOR = 22675
OBJECT_NAME = COSMOS 2251 DEB
X = 4125.510 [km]
Y = -5120.290 [km]
Z = 1890.355 [km]
X_DOT = -4.920 [km/s]
Y_DOT = 4.105 [km/s]
Z_DOT = 4.220 [km/s]
CR_R = 140.0 [m**2]
CT_R = 25.0 [m**2]
CT_T = 14200.0 [m**2]
CN_R = -9.0 [m**2]
CN_T = 42.0 [m**2]
CN_N = 195.0 [m**2]`,
  },
  {
    label: 'SENTINEL-2A (40697) vs SL-16 R/B (340 m)',
    filename: 'sentinel2a_sl16_conjunction.cdm',
    content: `CCSDS_CDM_VERS = 1.0
CREATION_DATE = 2026-12-11T14:10:00.000Z
ORIGINATOR = EU-SST
MESSAGE_ID = CDM-SENTINEL2A-SL16-002
TCA = 2026-12-12T21:05:44.120Z
MISS_DISTANCE = 340.0 [m]
RELATIVE_POSITION_R = 68.5 [m]
RELATIVE_POSITION_T = -290.0 [m]
RELATIVE_POSITION_N = 164.0 [m]
RELATIVE_VELOCITY_R = 8.2 [m/s]
RELATIVE_VELOCITY_T = -14210.0 [m/s]
RELATIVE_VELOCITY_N = -2140.0 [m/s]

OBJECT = OBJECT1
OBJECT_DESIGNATOR = 40697
OBJECT_NAME = SENTINEL-2A
X = 1280.120 [km]
Y = 5840.310 [km]
Z = 3940.800 [km]
X_DOT = -1.420 [km/s]
Y_DOT = -4.110 [km/s]
Z_DOT = 6.080 [km/s]
CR_R = 45.0 [m**2]
CT_R = 6.0 [m**2]
CT_T = 920.0 [m**2]
CN_R = -2.0 [m**2]
CN_T = 8.5 [m**2]
CN_N = 38.0 [m**2]

OBJECT = OBJECT2
OBJECT_DESIGNATOR = 26070
OBJECT_NAME = SL-16 R/B
X = 1280.210 [km]
Y = 5840.015 [km]
Z = 3940.910 [km]
X_DOT = 1.910 [km/s]
Y_DOT = 4.410 [km/s]
Z_DOT = -5.810 [km/s]
CR_R = 110.0 [m**2]
CT_R = -18.0 [m**2]
CT_T = 8400.0 [m**2]
CN_R = 11.0 [m**2]
CN_T = -24.0 [m**2]
CN_N = 135.0 [m**2]`,
  },
  {
    label: 'CARTOSAT-3 (44804) vs FENGYUN 1C DEB (610 m)',
    filename: 'cartosat3_fengyun_close_approach.cdm',
    content: `CCSDS_CDM_VERS = 1.0
CREATION_DATE = 2026-12-11T16:30:00.000Z
ORIGINATOR = 18SPCS
MESSAGE_ID = CDM-CARTOSAT3-FENGYUN-003
TCA = 2026-12-13T04:48:11.000Z
MISS_DISTANCE = 610.0 [m]
RELATIVE_POSITION_R = 115.0 [m]
RELATIVE_POSITION_T = 540.0 [m]
RELATIVE_POSITION_N = -260.0 [m]
RELATIVE_VELOCITY_R = -5.1 [m/s]
RELATIVE_VELOCITY_T = -13950.0 [m/s]
RELATIVE_VELOCITY_N = 1890.0 [m/s]

OBJECT = OBJECT1
OBJECT_DESIGNATOR = 44804
OBJECT_NAME = CARTOSAT-3
X = -2140.500 [km]
Y = 5490.200 [km]
Z = 3620.100 [km]
X_DOT = -2.110 [km/s]
Y_DOT = -3.890 [km/s]
Z_DOT = 6.190 [km/s]
CR_R = 52.0 [m**2]
CT_R = 4.5 [m**2]
CT_T = 1100.0 [m**2]
CN_R = 1.5 [m**2]
CN_T = -6.0 [m**2]
CN_N = 44.0 [m**2]

OBJECT = OBJECT2
OBJECT_DESIGNATOR = 31114
OBJECT_NAME = FENGYUN 1C DEB
X = -2140.390 [km]
Y = 5490.710 [km]
Z = 3619.850 [km]
X_DOT = 2.450 [km/s]
Y_DOT = 4.120 [km/s]
Z_DOT = -5.940 [km/s]
CR_R = 165.0 [m**2]
CT_R = -22.0 [m**2]
CT_T = 11500.0 [m**2]
CN_R = 14.0 [m**2]
CN_T = -30.0 [m**2]
CN_N = 210.0 [m**2]`,
  },
]

export function parseCcsdsCdm(text: string): CdmEvent {
  const header: Record<string, string> = {}
  const obj1: Record<string, string> = {}
  const obj2: Record<string, string> = {}
  let section: 'HEADER' | 'OBJECT1' | 'OBJECT2' = 'HEADER'

  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim()
    if (!line || line.startsWith('COMMENT') || !line.includes('=')) continue
    const idx = line.indexOf('=')
    const key = line.slice(0, idx).trim()
    let val = line.slice(idx + 1).trim()
    if (val.includes('[')) val = val.split('[')[0].trim()

    if (key === 'OBJECT') {
      if (val.toUpperCase() === 'OBJECT1') {
        section = 'OBJECT1'
        continue
      }
      if (val.toUpperCase() === 'OBJECT2') {
        section = 'OBJECT2'
        continue
      }
    }
    if (section === 'HEADER') header[key] = val
    else if (section === 'OBJECT1') obj1[key] = val
    else obj2[key] = val
  }

  if (!Object.keys(obj1).length || !Object.keys(obj2).length) {
    throw new Error('Invalid CCSDS CDM: missing OBJECT1 or OBJECT2 blocks.')
  }

  const parseObj = (kv: Record<string, string>, fallbackName: string): CdmObjectState => {
    const num = (k: string, d = 0) => (kv[k] !== undefined ? Number(kv[k]) : d)
    const x = num('X', 6800)
    const y = num('Y', 0)
    const z = num('Z', 0)
    const vx = num('X_DOT', 0)
    const vy = num('Y_DOT', 7.6)
    const vz = num('Z_DOT', 0)
    const pScale = Math.max(Math.abs(x), Math.abs(y), Math.abs(z)) < 100000 ? 1000 : 1
    const vScale = Math.max(Math.abs(vx), Math.abs(vy), Math.abs(vz)) < 50 ? 1000 : 1

    const crr = Math.max(1, num('CR_R', 100))
    const ctr = num('CT_R', 0)
    const ctt = Math.max(1, num('CT_T', 2500))
    const cnr = num('CN_R', 0)
    const cnt = num('CN_T', 0)
    const cnn = Math.max(1, num('CN_N', 100))

    return {
      name: kv.OBJECT_NAME || fallbackName,
      designator: kv.OBJECT_DESIGNATOR || '00000',
      rEciM: [x * pScale, y * pScale, z * pScale],
      vEciMS: [vx * vScale, vy * vScale, vz * vScale],
      covRtn: [
        [crr, ctr, cnr],
        [ctr, ctt, cnt],
        [cnr, cnt, cnn],
      ],
    }
  }

  const relPos: [number, number, number] = [
    Number(header.RELATIVE_POSITION_R ?? 0),
    Number(header.RELATIVE_POSITION_T ?? 0),
    Number(header.RELATIVE_POSITION_N ?? 0),
  ]
  const relVel: [number, number, number] = [
    Number(header.RELATIVE_VELOCITY_R ?? 0),
    Number(header.RELATIVE_VELOCITY_T ?? 0),
    Number(header.RELATIVE_VELOCITY_N ?? 0),
  ]
  const miss = Number(header.MISS_DISTANCE ?? Math.hypot(...relPos))

  return {
    messageId: header.MESSAGE_ID || 'CDM-CUSTOM',
    tcaUtc: header.TCA || '2026-12-12T00:00:00Z',
    missDistanceM: miss > 0 ? miss : Math.hypot(...relPos),
    relPosRtnM: relPos,
    relVelRtnMS: relVel,
    object1: parseObj(obj1, 'PRIMARY'),
    object2: parseObj(obj2, 'SECONDARY'),
  }
}

const dot = (a: [number, number, number], b: [number, number, number]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
const cross = (a: [number, number, number], b: [number, number, number]): [number, number, number] => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
]
const norm3 = (a: [number, number, number]): [number, number, number] => {
  const m = Math.hypot(a[0], a[1], a[2]) || 1
  return [a[0] / m, a[1] / m, a[2] / m]
}

export function computeFosterPc2D(
  relPos: [number, number, number],
  relVel: [number, number, number],
  cov1: number[][],
  cov2: number[][],
  hardBodyRadiusM = 20,
): FosterResult {
  const comb = [0, 1, 2].map((i) => [0, 1, 2].map((j) => cov1[i][j] + cov2[i][j]))
  const vMag = Math.hypot(...relVel)
  const uV: [number, number, number] = vMag < 1e-3 ? [0, 1, 0] : norm3(relVel)
  const ref: [number, number, number] = Math.abs(uV[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1]
  const uX = norm3(cross(ref, uV))
  const uY = norm3(cross(uV, uX))

  const bx = dot(uX, relPos)
  const by = dot(uY, relPos)

  const proj = (a: [number, number, number], b: [number, number, number]) => {
    let sum = 0
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) sum += a[i] * comb[i][j] * b[j]
    return sum
  }

  const c00 = proj(uX, uX) + 1e-3
  const c01 = proj(uX, uY)
  const c11 = proj(uY, uY) + 1e-3
  const det = c00 * c11 - c01 * c01
  const inv00 = c11 / det
  const inv01 = -c01 / det
  const inv11 = c00 / det

  const mahal = Math.sqrt(Math.max(0, inv00 * bx * bx + 2 * inv01 * bx * by + inv11 * by * by))

  const nR = 24
  const nT = 48
  const dr = hardBodyRadiusM / nR
  const dth = (2 * Math.PI) / nT
  const normConst = 1 / (2 * Math.PI * Math.sqrt(det))
  let pcSum = 0

  for (let ir = 0; ir < nR; ir++) {
    const r = (ir + 0.5) * dr
    for (let it = 0; it < nT; it++) {
      const th = (it + 0.5) * dth
      const dx = r * Math.cos(th) - bx
      const dy = r * Math.sin(th) - by
      const q = inv00 * dx * dx + 2 * inv01 * dx * dy + inv11 * dy * dy
      pcSum += normConst * Math.exp(-0.5 * q) * r
    }
  }
  const pc = Math.min(1, Math.max(0, pcSum * dr * dth))

  const tr = c00 + c11
  const disc = Math.sqrt(Math.max(0, (c00 - c11) ** 2 + 4 * c01 * c01))
  const lMax = Math.max(1e-3, 0.5 * (tr + disc))
  const lMin = Math.max(1e-3, 0.5 * (tr - disc))
  const angleRad = 0.5 * Math.atan2(2 * c01, c00 - c11)

  return {
    pc,
    bPlaneMissM: [Number(bx.toFixed(2)), Number(by.toFixed(2))],
    bPlaneMissMagM: Number(Math.hypot(bx, by).toFixed(2)),
    mahalanobisSigma: Number(mahal.toFixed(3)),
    sigmaMajorM: Number(Math.sqrt(lMax).toFixed(2)),
    sigmaMinorM: Number(Math.sqrt(lMin).toFixed(2)),
    ellipseAngleDeg: Number(((angleRad * 180) / Math.PI).toFixed(2)),
  }
}

export function optimizeAvoidanceManeuverClient(
  cdmText: string,
  hardBodyRadiusM = 20,
  pcTarget = 1e-4,
  spacecraftMassKg = 450,
  ispS = 220,
): ManeuverPlanResult {
  const event = parseCcsdsCdm(cdmText)
  const baseline = computeFosterPc2D(
    event.relPosRtnM,
    event.relVelRtnMS,
    event.object1.covRtn,
    event.object2.covRtn,
    hardBodyRadiusM,
  )

  const rMag = Math.max(6.5e6, Math.hypot(...event.object1.rEciM))
  const n = Math.sqrt(MU_EARTH_M3_S2 / Math.pow(rMag, 3))
  const leadHoursList = [1, 3, 6, 12, 18, 24]
  const tradeCurve: TradeCurvePoint[] = []

  for (const leadH of leadHoursList) {
    const dtS = leadH * 3600
    let bestDv: number | null = null
    let bestPc = baseline.pc
    let bestMiss = event.missDistanceM

    for (const sign of [1, -1]) {
      for (let step = 1; step <= 160; step++) {
        const dvSigned = sign * (step * (1.5 / 160))
        const dR = ((2 * dvSigned) / n) * (1 - Math.cos(n * dtS))
        const dT = -3 * dvSigned * dtS + ((4 * dvSigned) / n) * Math.sin(n * dtS)
        const shifted: [number, number, number] = [
          event.relPosRtnM[0] + dR,
          event.relPosRtnM[1] + dT,
          event.relPosRtnM[2],
        ]
        const res = computeFosterPc2D(shifted, event.relVelRtnMS, event.object1.covRtn, event.object2.covRtn, hardBodyRadiusM)
        if (res.pc <= pcTarget) {
          if (bestDv === null || Math.abs(dvSigned) < Math.abs(bestDv)) {
            bestDv = dvSigned
            bestPc = res.pc
            bestMiss = Math.hypot(...shifted)
          }
          break
        }
      }
    }

    if (bestDv === null) {
      bestDv = 1.5
      const shifted: [number, number, number] = [event.relPosRtnM[0], event.relPosRtnM[1] - 3 * bestDv * dtS, event.relPosRtnM[2]]
      const res = computeFosterPc2D(shifted, event.relVelRtnMS, event.object1.covRtn, event.object2.covRtn, hardBodyRadiusM)
      bestPc = res.pc
      bestMiss = Math.hypot(...shifted)
    }

    const propKg = spacecraftMassKg * (1 - Math.exp(-Math.abs(bestDv) / (ispS * G0_M_S2)))
    tradeCurve.push({
      leadHours: leadH,
      requiredDvMS: Number(Math.abs(bestDv).toFixed(4)),
      burnDirection: bestDv >= 0 ? 'Posigrade (+T)' : 'Retrograde (-T)',
      propellantKg: Number(propKg.toFixed(4)),
      postBurnPc: bestPc,
      postBurnMissM: Number(bestMiss.toFixed(1)),
    })
  }

  const optimal = tradeCurve.reduce((a, b) => (b.requiredDvMS < a.requiredDvMS ? b : a), tradeCurve[0])
  const emerg = tradeCurve[0]
  const savingsPct = emerg.propellantKg > 0 ? ((emerg.propellantKg - optimal.propellantKg) / emerg.propellantKg) * 100 : 0

  return {
    messageId: event.messageId,
    tcaUtc: event.tcaUtc,
    object1Name: event.object1.name,
    object2Name: event.object2.name,
    missDistanceM: Number(event.missDistanceM.toFixed(2)),
    pcTarget,
    baseline,
    maneuverRequired: baseline.pc > pcTarget,
    recommendedBurn: {
      ...optimal,
      propellantSavingsVs1hPct: Number(savingsPct.toFixed(2)),
    },
    tradeCurve,
    event,
  }
}
