// UNIV SECURITY — Facial Scan 3D point-cloud mesh animation theme (design asset)
// Target: KDE Plasma 6.8+ lock-screen Face authenticator / UNIV SECURITY app overlay.
// Bind `state` to daemon status: "idle" | "scanning" | "success" | "error".
import QtQuick 2.15

Item {
    id: root
    width: 320; height: 340
    property string state: "idle"
    property color accent: state === "success" ? "#34d399"
                         : state === "error"   ? "#f87171"
                         : state === "scanning" ? "#22d3ee"
                         : "#3b82f6"
    property real angle: 0
    property real scanY: -1.25
    property real t: 0
    property var pts: []
    property var edges: []

    function buildFace() {
        var p = [], e = [], grid = {}
        for (var iy = -15; iy <= 15; iy++) {
            var v = iy / 15.0
            for (var ix = -15; ix <= 15; ix++) {
                var u = ix / 15.0
                if ((u / 0.86) * (u / 0.86) + (v / 1.04) * (v / 1.04) > 1.0) continue
                var taper = 1.0 - 0.32 * Math.pow(Math.max(0, v), 1.6)
                var x = u * 0.78 * taper
                var y = v * 0.98
                var z = 0.42 * Math.sqrt(Math.max(0, 1 - (u / 0.88) * (u / 0.88) - (v / 1.07) * (v / 1.07)))
                z += 0.24 * Math.exp(-((u / 0.09) * (u / 0.09) + ((v - 0.10) / 0.20) * ((v - 0.10) / 0.20)))
                z += 0.055 * Math.exp(-((u / 0.38) * (u / 0.38) + ((v - 0.48) / 0.11) * ((v - 0.48) / 0.11)))
                for (var s = -1; s <= 1; s += 2) {
                    z -= 0.095 * Math.exp(-(((u - s * 0.34) / 0.14) * ((u - s * 0.34) / 0.14) + ((v + 0.17) / 0.09) * ((v + 0.17) / 0.09)))
                    z += 0.04 * Math.exp(-(((u - s * 0.34) / 0.20) * ((u - s * 0.34) / 0.20) + ((v + 0.33) / 0.06) * ((v + 0.33) / 0.06)))
                }
                var idx = p.length
                p.push([x, y, z]); grid[[ix, iy]] = idx
                if (grid[[ix - 1, iy]] !== undefined) e.push([grid[[ix - 1, iy]], idx])
                if (grid[[ix, iy - 1]] !== undefined) e.push([grid[[ix, iy - 1]], idx])
            }
        }
        pts = p; edges = e
    }

    function project(pt) {
        var x = pt[0], y = pt[1], z = pt[2]
        var ca = Math.cos(angle), sa = Math.sin(angle)
        var tilt = Math.sin(angle * 0.7) * 0.10 - 0.05
        var ct = Math.cos(tilt), st = Math.sin(tilt)
        var xr = x * ca + z * sa
        var zr = -x * sa + z * ca
        var yr = y * ct - zr * st
        var zr2 = y * st + zr * ct
        var k = 2.9 / (3.1 - zr2)
        return [cx + xr * R * k, cy + yr * R * k, zr2]
    }

    readonly property real cx: width / 2
    readonly property real cy: height / 2 - 6
    readonly property real R: Math.min(width, height) * 0.39

    Component.onCompleted: buildFace()

    Timer {
        interval: 33; repeat: true; running: true
        onTriggered: {
            root.t += 0.06
            root.angle += root.state === "scanning" ? 0.012 : 0.005
            if (root.state === "scanning") {
                root.scanY += 0.045
                if (root.scanY > 1.25) root.scanY = -1.25
            } else root.scanY = -1.25
            canvas.requestPaint()
        }
    }

    Rectangle {
        anchors.fill: parent; radius: 18
        gradient: Gradient {
            GradientStop { position: 0.0; color: "#0a1226" }
            GradientStop { position: 1.0; color: "#060a16" }
        }
        border.color: "#1e2d4d"; border.width: 1
    }

    Canvas {
        id: canvas
        anchors.fill: parent; anchors.margins: 8
        onPaint: {
            var ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            if (root.pts.length === 0) return
            var cx = root.cx, cy = root.cy, R = root.R
            var base = root.accent

            function withAlpha(c, a) {
                return "rgba(" + Math.round(c.r * 255) + "," + Math.round(c.g * 255) + "," + Math.round(c.b * 255) + "," + a + ")"
            }
            var proj = root.pts.map(function (p) { return root.project(p) })

            // mesh edges
            ctx.lineWidth = 0.8
            for (var i = 0; i < root.edges.length; i++) {
                var a = root.edges[i][0], b = root.edges[i][1]
                ctx.strokeStyle = withAlpha(base, 0.18)
                ctx.beginPath()
                ctx.moveTo(proj[a][0], proj[a][1]); ctx.lineTo(proj[b][0], proj[b][1]); ctx.stroke()
            }
            // sweeping scan plane
            if (root.state === "scanning") {
                var sy = cy + root.scanY * R * 0.92
                var g = ctx.createLinearGradient(cx - width * 0.40, sy, cx + width * 0.40, sy)
                g.addColorStop(0.0, withAlpha(base, 0))
                g.addColorStop(0.5, withAlpha(base, 0.75))
                g.addColorStop(1.0, withAlpha(base, 0))
                ctx.strokeStyle = g; ctx.lineWidth = 1.8
                ctx.beginPath(); ctx.moveTo(cx - width * 0.40, sy); ctx.lineTo(cx + width * 0.40, sy); ctx.stroke()
            }
            // depth-sorted points
            var order = proj.map(function (_, idx) { return idx })
            order.sort(function (a, b) { return proj[a][2] - proj[b][2] })
            for (var k = 0; k < order.length; k++) {
                var idx = order[k], q = proj[idx], y3 = root.pts[idx][1]
                var hot = root.state === "scanning" && Math.abs(y3 - root.scanY) < 0.055
                var rad = (hot ? 2.6 : 1.4) * (0.85 + Math.max(0, q[2]) * 0.35)
                ctx.fillStyle = hot ? "rgba(255,255,255,0.96)" : withAlpha(base, 0.82)
                ctx.beginPath(); ctx.arc(q[0], q[1], rad, 0, Math.PI * 2); ctx.fill()
            }
        }
    }

    Text {
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.bottom: parent.bottom; anchors.bottomMargin: 16
        color: "#e6f1ff"; font.bold: true; font.pixelSize: 13
        text: root.state === "scanning" ? "SCANNING…"
            : root.state === "success" ? "IDENTITY VERIFIED"
            : root.state === "error" ? "SCAN FAILED" : "FACIAL SCAN · STANDBY"
    }
}
