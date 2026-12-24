"""The window: five steps on the left, 3D view on the right."""
import os
import sys
import threading
import time
import traceback

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from pyvistaqt import QtInteractor

from . import __version__
from . import fluent_io as fio
from .core import (Project, estimate_grid, get_region, pinch_warning, level_in_region, porosity_in_region,
                   preview_lattice)
from .session import MESH_TYPES, SURFACE_METHODS, Session, default_folder
from .struts import is_strut
from . import newshapes
from .edition import GEOMETRY_ONLY, NAME

KINDS = {"gyroid": "Gyroid", "diamond": "Diamond", "schwarz_p": "Schwarz P", "iwp": "IWP", "neovius": "Neovius",
         "lidinoid": "Lidinoid", "strut_kelvin": "Struts: Kelvin (foam)", "strut_octet": "Struts: octet",
         "strut_bcc": "Struts: BCC", "strut_fcc": "Struts: FCC", "strut_cubic": "Struts: cubic",
         "strut_diamond": "Struts: diamond"}
SHAPES = {"cylinder": "Round tube", "cuboid": "Rectangular duct", "annulus": "Ring (annulus)",
          "sphere": "Sphere in a box"}
COLORS = dict(inlet="#3b82c4", outlet="#c4574b", wall_domain="#c9ced6", wall_lattice="#d9a441")


class Job(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    step = QtCore.Signal(float, str)
    line = QtCore.Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(lambda f, m="": self.step.emit(float(f), str(m))))
        except (RuntimeError, ValueError, MemoryError, OSError) as e:
            self.failed.emit(str(e) or type(e).__name__)
        except Exception:
            self.line.emit(traceback.format_exc())
            self.failed.emit("Unexpected error, details are in the log.")


class NoWheel(QtCore.QObject):
    """Scrolling the panel must not change the number or list under the mouse: hand the wheel to the panel."""
    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.Wheel:
            e.ignore()
            return True
        return False


class NoInput(QtCore.QObject):
    """The self-test must not depend on somebody touching the mouse or keyboard meanwhile."""
    TYPES = {QtCore.QEvent.Wheel, QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonRelease,
             QtCore.QEvent.MouseButtonDblClick, QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease}

    def eventFilter(self, obj, e):
        return e.type() in self.TYPES and e.spontaneous()


def spin(v, lo, hi, step, dec=2, suffix=" mm"):
    s = QtWidgets.QDoubleSpinBox()
    s.setDecimals(dec)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    s.setValue(v)
    s.setKeyboardTracking(False)
    return s


def combo(items):
    c = QtWidgets.QComboBox()
    for k, v in items.items():
        c.addItem(v, k)
    return c


def kind_combo():
    """The six TPMS and the struts, then the new shapes by family, each with its idea as a tooltip."""
    c = combo(KINDS)
    c.setMaxVisibleItems(30)
    for fam, title in newshapes.FAMILIES.items():
        c.insertSeparator(c.count())
        c.addItem(f"New {fam}: {title}")
        c.model().item(c.count() - 1).setEnabled(False)
        for k, s in newshapes.SHAPES.items():
            if s["id"][0] == fam:
                only = "  (STL only)" if GEOMETRY_ONLY and newshapes.stl_only(k) else ""
                c.addItem("   " + newshapes.label(k) + ("  (good flow)" if newshapes.good_flow(k) else "") + only, k)
                c.setItemData(c.count() - 1, s["idea"], QtCore.Qt.ToolTipRole)
    return c


def new_shape_note(kind, form):
    """One or two lines on a new shape: what it is, and what the tests showed for this form."""
    s = newshapes.SHAPES[kind]
    t = newshapes.TESTS.get(f"{s['id']}_{form}", {})
    if not t:
        cad = ""
    elif t.get("cad"):
        cad = "Test (tube 20 mm, cell 10 mm, 75 %): clean CAD worked."
    elif GEOMETRY_ONLY:
        other = "network" if form == "sheet" else "sheet"
        cad = ("<b>STL only</b>: in the test (tube 20 mm, cell 10 mm, 75 %) this form gave no clean CAD (STEP), its detail "
               "is too fine. Build geometry, then Save all files gives the STL."
               + ("" if newshapes.stl_only(kind) else f" The {other} form does give STEP."))
    else:
        cad = ("Test (tube 20 mm, cell 10 mm, 75 %): clean CAD was refused (detail too fine for the patches), "
               "the fast surface meshed. Another porosity may work." if t.get("mesh") else
               "Test (tube 20 mm, cell 10 mm, 75 %): meshing failed.")
    if t.get("notes"):
        cad += " Note: " + "; ".join(t["notes"]) + "."
    flow = newshapes.flow_note(kind, form)
    return f"{s['name']}: {s['idea']}<br>{cad}" + (f"<br>{flow}" if flow else "")


class Window(QtWidgets.QMainWindow):
    def __init__(self, folder=None):
        super().__init__()
        self.setWindowTitle(f"{NAME} {__version__}")
        self.resize(1360, 860)
        self.job = None
        self.stale = False
        self.s = Session(Project(), folder, log=self._log_any_thread)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.preview)
        self._build()
        self._fluent_status()
        self._kind_changed()
        self._shape_changed()

    # ------------------------------------------------------------------ layout
    def _build(self):
        left = QtWidgets.QWidget()
        L = QtWidgets.QVBoxLayout(left)

        # 1 geometry
        g, f = self._group("1  Geometry")
        self.kind = kind_combo()
        self.form = combo({"sheet": "Sheet (thin wall)", "network": "Network (solid on one side)"})
        self.cell = spin(10, 0.5, 500, 0.5)
        self.por = spin(75, 5, 97, 1, 1, " %")
        self.info = QtWidgets.QLabel()
        self.info.setWordWrap(True)
        self.shape = combo(SHAPES)
        self.dia, self.din = spin(20, 1, 1000, 1), spin(8, 0.5, 900, 1)
        self.w, self.hgt = spin(20, 1, 1000, 1), spin(20, 1, 1000, 1)
        self.len = spin(20, 1, 2000, 1)
        self.up, self.down = spin(10, 0, 2000, 1), spin(20, 0, 2000, 1)
        self.h = spin(0.4, 0.02, 10, 0.05, 3)
        self.rows = {}
        for name, lab, wid in [("kind", "Lattice", self.kind), ("form", "Type", self.form),
                               ("cell", "Cell size", self.cell), ("por", "Porosity", self.por), ("info", "", self.info),
                               ("shape", "Shape", self.shape), ("dia", "Diameter", self.dia),
                               ("din", "Inner diameter", self.din), ("w", "Width", self.w), ("hgt", "Height", self.hgt),
                               ("len", "Lattice length", self.len), ("up", "Empty inlet length", self.up),
                               ("down", "Empty outlet length", self.down), ("h", "Triangle size", self.h)]:
            lb = QtWidgets.QLabel(lab)
            f.addRow(lb, wid)
            self.rows[name] = (lb, wid)
        self.h.setToolTip("Size of the triangles of the fast surface. Half the size: 4x the triangles, 8x the memory.")
        self.b_geo = self._button(f, "Build geometry", self.do_geometry)
        L.addWidget(g)

        # 2 CAD
        g, f = self._group("2  Clean CAD (STEP)")
        lab = QtWidgets.QLabel("Smooth faces and real solids for SpaceClaim, SolidWorks, Fluent and others. "
                               "Writes lattice.step and fluid.step.")
        lab.setWordWrap(True)
        f.addRow(lab)
        self.b_cad = self._button(f, "Make clean CAD", self.do_cad)
        L.addWidget(g)

        # 3 surface
        g, f = self._group("3  Surface mesh")
        g.setVisible(not GEOMETRY_ONLY)
        self.surf = combo(SURFACE_METHODS)
        self.ssize = spin(0.5, 0.02, 20, 0.05, 3)
        f.addRow("Made with", self.surf)
        self.ss_lab = QtWidgets.QLabel("Triangle size")
        f.addRow(self.ss_lab, self.ssize)
        self.b_surf = self._button(f, "Make surface mesh", self.do_surface)
        L.addWidget(g)

        # 4 volume
        g, f = self._group("4  Volume mesh")
        g.setVisible(not GEOMETRY_ONLY)
        self.vtype = combo(MESH_TYPES)
        self.vmax = spin(1.0, 0.05, 50, 0.1)
        self.layers = QtWidgets.QSpinBox()
        self.layers.setRange(0, 30)
        self.layers.setValue(3)
        self.aspect, self.growth = spin(10, 1, 200, 1, 1, ""), spin(1.2, 1, 2, 0.05, 2, "")
        f.addRow("Made with", self.vtype)
        self.v_rows = []
        for lab, wid, fl in [("Largest cell", self.vmax, False), ("Prism layers", self.layers, True),
                             ("Base / first height", self.aspect, True), ("Layer growth", self.growth, True)]:
            lb = QtWidgets.QLabel(lab)
            f.addRow(lb, wid)
            self.v_rows.append((lb, wid, fl))
        self.b_vol = self._button(f, "Make volume mesh", self.do_volume)
        L.addWidget(g)

        # 5 export
        g, f = self._group("3  Save files" if GEOMETRY_ONLY else "5  Save files")
        self.folder = QtWidgets.QLineEdit(self.s.folder)
        pick = QtWidgets.QPushButton("...")
        pick.setFixedWidth(32)
        pick.clicked.connect(self._pick_folder)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.folder)
        row.addWidget(pick)
        f.addRow("Folder", row)
        self.axis = combo({"z": "z", "x": "x", "y": "y"})
        self.units = combo({"m": "metres", "mm": "millimetres"})
        f.addRow("Flow direction", self.axis)
        if not GEOMETRY_ONLY:
            f.addRow("Fluent file units", self.units)
        self.b_save = self._button(f, "Save all files", self.do_export)
        b = QtWidgets.QPushButton("Open folder")
        b.clicked.connect(self._open_folder)
        f.addRow(b)
        L.addWidget(g)

        # settings
        g, f = self._group("Settings")
        self.fl_info = QtWidgets.QLabel()
        self.fl_info.setWordWrap(True)
        self.fl_root = QtWidgets.QLineEdit()
        self.fl_root.setPlaceholderText("only if Fluent is not found by itself")
        self.fl_root.editingFinished.connect(self._fluent_status)
        if not GEOMETRY_ONLY:
            f.addRow(self.fl_info)
            f.addRow("Ansys folder", self.fl_root)
        self.threads = QtWidgets.QSpinBox()
        self.threads.setRange(1, max(1, os.cpu_count() or 1))
        self.threads.setValue(min(4, os.cpu_count() or 1))
        if not GEOMETRY_ONLY:                    # Gmsh is only used for the volume mesh
            f.addRow("Gmsh threads", self.threads)
        row = QtWidgets.QHBoxLayout()
        for t, fn in (("Open project", self.open_project), ("Save project", self.save_project)):
            b = QtWidgets.QPushButton(t)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        L.addWidget(g)
        L.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(left)
        scroll.setMinimumWidth(390)
        scroll.setMaximumWidth(460)

        # right side
        right = QtWidgets.QWidget()
        R = QtWidgets.QVBoxLayout(right)
        bar = QtWidgets.QHBoxLayout()
        self.view = combo({"preview": "Preview"})
        self.view.setMinimumWidth(190)
        self.view.currentIndexChanged.connect(self.show_view)
        self.clip = QtWidgets.QCheckBox("Cut open")
        self.clip.toggled.connect(self.show_view)
        self.mesh_edges = QtWidgets.QCheckBox("Mesh lines")
        self.mesh_edges.toggled.connect(self.show_view)
        fit = QtWidgets.QPushButton("Fit view")
        fit.clicked.connect(lambda: self._camera())
        self.state = QtWidgets.QLabel()
        for wdg in (QtWidgets.QLabel("Show"), self.view, self.clip, self.mesh_edges, fit):
            bar.addWidget(wdg)
        bar.addWidget(self.state, 1)
        R.addLayout(bar)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.pl = QtInteractor(split)
        self.pl.set_background("white")
        split.addWidget(self.pl)
        tabs = QtWidgets.QTabWidget()
        self.results = QtWidgets.QPlainTextEdit()
        self.results.setReadOnly(True)
        self.logbox = QtWidgets.QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(20000)
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.results.setFont(font)
        self.logbox.setFont(font)
        tabs.addTab(self.results, "Results")
        tabs.addTab(self.logbox, "Log")
        split.addWidget(tabs)
        split.setSizes([620, 170])
        R.addWidget(split, 1)
        low = QtWidgets.QHBoxLayout()
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setFormat("Ready")
        self.b_stop = QtWidgets.QPushButton("Stop")
        self.b_stop.setEnabled(False)
        self.b_stop.clicked.connect(self.stop)
        low.addWidget(self.bar, 1)
        low.addWidget(self.b_stop)
        R.addLayout(low)
        main = QtWidgets.QSplitter()
        main.addWidget(scroll)
        main.addWidget(right)
        main.setStretchFactor(1, 1)
        self.setCentralWidget(main)
        self.no_wheel = NoWheel(self)
        for wdg in left.findChildren(QtWidgets.QAbstractSpinBox) + left.findChildren(QtWidgets.QComboBox):
            wdg.installEventFilter(self.no_wheel)

        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.shape.currentIndexChanged.connect(self._shape_changed)
        self.surf.currentIndexChanged.connect(self._enable)
        self.vtype.currentIndexChanged.connect(self._enable)
        self.form.currentIndexChanged.connect(self.changed)
        for wdg in (self.cell, self.por, self.dia, self.din, self.w, self.hgt, self.len, self.up, self.down, self.h):
            wdg.valueChanged.connect(self.changed)

    def _group(self, title):
        g = QtWidgets.QGroupBox(title)
        f = QtWidgets.QFormLayout(g)
        f.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        return g, f

    def _button(self, form, text, fn):
        b = QtWidgets.QPushButton(text)
        b.setMinimumHeight(30)
        b.clicked.connect(lambda: fn())
        form.addRow(b)
        return b

    # ------------------------------------------------------------------ settings
    def _kind_changed(self, *_):
        for w_ in self.rows["form"]:
            w_.setVisible(not is_strut(self.kind.currentData()))
        self.changed()

    def _shape_changed(self, *_):
        s = self.shape.currentData()
        show = dict(dia=s != "cuboid", din=s == "annulus", w=s == "cuboid", hgt=s == "cuboid", len=s != "sphere")
        for k, v in show.items():
            for w_ in self.rows[k]:
                w_.setVisible(v)
        self.changed()

    def _fluent_status(self):
        exe = None if GEOMETRY_ONLY else fio.find_fluent(self.fl_root.text().strip())
        self.has_fluent = bool(exe)
        self.fl_info.setText(f"Ansys Fluent found ({fio.fluent_version(exe)})." if exe else
                             "Ansys Fluent not found: the Fluent options are off. All Gmsh options work without it.")
        self.fl_info.setToolTip(exe or "")
        for c, keys in ((self.surf, ["fluent"]), (self.vtype, ["fm-poly", "fm-polyhex"])):
            for k in keys:
                c.model().item(c.findData(k)).setEnabled(self.has_fluent)
            if not c.model().item(c.currentIndex()).isEnabled():
                c.setCurrentIndex(0)
        self._enable()

    def _enable(self, *_):
        busy = self.job is not None
        geo = self.s.geo is not None and not self.stale
        strut = is_strut(self.kind.currentData())
        self.b_geo.setEnabled(not busy)
        self.b_cad.setEnabled(not busy and not strut)
        self.b_cad.setText("Clean CAD: not for strut lattices" if strut else "Make clean CAD")
        i = self.surf.findData("cad")
        self.surf.model().item(i).setEnabled(not strut)
        if strut and self.surf.currentIndex() == i:
            self.surf.setCurrentIndex(0)
        for b in (self.b_surf, self.b_vol, self.b_save):
            b.setEnabled(geo and not busy)
        self.b_stop.setEnabled(busy)
        own = self.surf.currentData() != "fast"
        self.ssize.setVisible(own)
        self.ss_lab.setVisible(own)
        fl = self.vtype.currentData() != "tet"
        for lb, wdg, f in self.v_rows:
            lb.setVisible(f == fl)
            wdg.setVisible(f == fl)

    def project(self):
        """Read the window into the project."""
        p = self.s.p
        t, sh, d = p.tpms, p.shape, p.domain
        t.kind, t.form = self.kind.currentData(), self.form.currentData()
        t.cell = [self.cell.value()] * 3
        sh.shape = self.shape.currentData()
        sh.diameter, sh.inner_diameter = self.dia.value(), self.din.value()
        sh.width, sh.height, sh.length = self.w.value(), self.hgt.value(), self.len.value()
        key = (t.kind, t.form, t.cell[0], self.por.value(), sh.shape, sh.diameter, sh.inner_diameter, sh.width, sh.height,
               sh.length)
        if getattr(self, "_lev", (None,))[0] != key:
            self._lev = (key, level_in_region(p, self.por.value() / 100))
        t.level = t.level_end = self._lev[1]
        d.inlet_ext, d.outlet_ext = self.up.value(), self.down.value()
        p.mesh.h = self.h.value()
        d.mode = "embedded" if sh.shape == "sphere" else "fill"
        if d.mode == "embedded":
            gap = 5 * p.mesh.h                       # the lattice must not touch the box
            d.upstream, d.downstream = max(self.up.value(), gap), max(self.down.value(), gap)
            d.width = d.height = 2 * self.dia.value()
        d.surface_size = max(1.5, 2 * p.mesh.h)
        p.surface.method, p.surface.size = self.surf.currentData(), self.ssize.value()
        p.volume.mesh_type, p.volume.max_size = self.vtype.currentData(), self.vmax.value()
        p.volume.threads = self.threads.value()
        p.fluent.fm_layers, p.fluent.fm_first_aspect = self.layers.value(), self.aspect.value()
        p.fluent.fm_layer_growth, p.fluent.fluent_root = self.growth.value(), self.fl_root.text().strip()
        p.fluent.units, p.export_axis = self.units.currentData(), self.axis.currentData()
        self.s.folder = os.path.abspath(self.folder.text().strip() or default_folder())
        return p

    def apply_project(self, p):
        """Put a project on the window."""
        self._loading = True
        t, sh = p.tpms, p.shape
        side = sh.shape == "cube"
        for c, v in ((self.kind, t.kind), (self.form, t.form), (self.shape, "cuboid" if side else sh.shape),
                     (self.surf, p.surface.method), (self.vtype, p.volume.mesh_type), (self.axis, p.export_axis),
                     (self.units, p.fluent.units)):
            c.setCurrentIndex(max(0, c.findData(v)))
        for wdg, v in ((self.cell, t.cell[0]), (self.dia, sh.diameter), (self.din, sh.inner_diameter),
                       (self.w, sh.side if side else sh.width), (self.hgt, sh.side if side else sh.height),
                       (self.len, sh.side if side else sh.length), (self.up, p.domain.inlet_ext),
                       (self.down, p.domain.outlet_ext), (self.h, p.mesh.h), (self.ssize, p.surface.size),
                       (self.vmax, p.volume.max_size), (self.layers, p.fluent.fm_layers),
                       (self.aspect, p.fluent.fm_first_aspect), (self.growth, p.fluent.fm_layer_growth),
                       (self.por, 100 * porosity_in_region(p))):
            wdg.setValue(v)
        self._loading = False
        self.s.p = p
        self._kind_changed()
        self._shape_changed()

    def changed(self, *_):
        if getattr(self, "_loading", False):
            return
        self.stale = self.s.geo is not None
        self.timer.start()

    # ------------------------------------------------------------------ preview
    def preview(self):
        if self.job is not None:
            self.timer.start()
            return
        try:
            p = self.project()
            V, F, _ = preview_lattice(p)
        except (ValueError, RuntimeError, MemoryError) as e:
            self.info.setText(f"<span style='color:#b3261e'>{e}</span>")
            return
        t = p.tpms
        n = estimate_grid(p)[3] / 1e6
        txt = f"Strut diameter {2 * t.level * min(t.cell):.2f} mm" if is_strut(t.kind) else f"Level t = {t.level:.3f}"
        if newshapes.is_new(t.kind):
            txt += "<br><span style='color:#555'>" + new_shape_note(t.kind, t.form) + "</span>"
        warn = [pinch_warning(t)]
        if n > p.mesh.max_points / 1e6:
            warn.append(f"{n:.0f} M grid points is too many: use a larger triangle size.")
        if p.mesh.h > min(t.cell) / 20:
            warn.append(f"Triangle size is coarse for this cell, use {min(t.cell) / 25:.2g} mm or less.")
        warn = " ".join(w_ for w_ in warn if w_)
        self.info.setText(txt + (f"<br><span style='color:#b3261e'>{warn}</span>" if warn else ""))
        self.info.setMinimumHeight(self.info.heightForWidth(self.info.width()))     # else a long note can lose a line
        self._pv = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3), F]).ravel()) if len(F) else None
        self._set_views("preview")
        self._enable()

    def _duct(self):
        p = self.s.p
        reg, d = get_region(p.shape), p.domain
        if d.mode == "embedded":
            return pv.Box((-d.width / 2, d.width / 2, -d.height / 2, d.height / 2, -d.upstream, reg.L + d.downstream))
        z0, z1 = -d.inlet_ext, reg.L + d.outlet_ext
        if p.shape.shape == "cuboid":
            return pv.Box((-reg.hx, reg.hx, -reg.hy, reg.hy, z0, z1))
        return pv.Cylinder(center=(0, 0, (z0 + z1) / 2), direction=(0, 0, 1), radius=reg.hx, height=z1 - z0,
                           resolution=90, capping=False)

    # ------------------------------------------------------------------ steps
    def start(self, name, fn, after):
        if self.job is not None:
            return
        self.project()
        self.logbox.appendPlainText(f"--- {name} ---")
        self.t0 = time.time()
        self.s.stopped = False
        self.job = Job(fn)
        self.job.step.connect(self._progress)
        self.job.line.connect(self.logbox.appendPlainText)
        self.job.done.connect(lambda r: self._finish(name, after))
        self.job.failed.connect(lambda m: self._finish(name, None, m))
        self._progress(0.0, name)
        self._enable()
        self.job.start()

    def _progress(self, f, msg):
        self.bar.setValue(int(1000 * min(max(f, 0), 1)))
        self.bar.setFormat(f"{msg}  ({time.time() - self.t0:.0f} s)")

    def _finish(self, name, after, error=None):
        self.job.wait()
        self.job = None
        self._results()
        if error and getattr(self.s, "stopped", False):
            self.bar.setValue(0)
            self.bar.setFormat(f"{name}: stopped")
            self._enable()
            return
        if error:
            self.bar.setValue(0)
            self.bar.setFormat(f"{name}: failed")
            self.logbox.appendPlainText("ERROR: " + error)
            self._enable()
            if not self.property("quiet"):
                QtWidgets.QMessageBox.warning(self, name, error)
            return
        self.bar.setValue(1000)
        self.bar.setFormat(f"{name}: done in {time.time() - self.t0:.0f} s")
        if after:
            self._set_views(after)
        self._enable()

    def do_geometry(self):
        self.timer.stop()
        self.stale = False
        self.start("Build geometry", self.s.generate, "surface")

    def do_cad(self):
        fresh = self.s.geo is None or self.stale
        self.timer.stop()
        self.stale = False

        def work(progress):
            if fresh:
                self.s.generate(lambda f, m="": progress(0.05 * f, m))
            return self.s.make_cad(lambda f, m="": progress(0.05 + 0.95 * f, m))
        self.start("Make clean CAD", work, "cad")

    def do_surface(self):
        self.start("Make surface mesh", self.s.make_surface, "surface")

    def do_volume(self):
        self.start("Make volume mesh", self.s.volume_mesh, "volume")

    def do_export(self):
        self.start("Save all files", lambda pr: self.s.export(), None)

    def stop(self):
        if self.job is not None and not self.s.stop():
            self.bar.setFormat("This short step cannot be stopped, please wait")

    def closeEvent(self, e):
        if self.job is not None:
            self.s.stop()
            self.job.wait(5000)
        self.pl.close()
        e.accept()

    # ------------------------------------------------------------------ views
    def _set_views(self, want):
        items = {"preview": "Preview"}
        if self.s.geo is not None and not self.stale:
            items["surface"] = "Fluid (fast surface)" if GEOMETRY_ONLY else "Surface mesh (fluid)"
            items["lattice"] = "Lattice"
            if self.s.cad:
                items["cad"] = "Clean CAD faces"
            if self.s.vol:
                items["volume"] = "Volume mesh"
        self.view.blockSignals(True)
        self.view.clear()
        for k, v in items.items():
            self.view.addItem(v, k)
        self.view.setCurrentIndex(max(0, self.view.findData(want)))
        self.view.blockSignals(False)
        self.state.setText("<span style='color:#b3261e'>Settings changed: press Build geometry</span>"
                           if self.stale else "")
        self.show_view()

    def _clipped(self, m):
        if not self.clip.isChecked():
            return m
        if isinstance(m, pv.UnstructuredGrid):                  # whole cells, so the mesh stays readable
            c = m.cell_centers().points
            return m.extract_cells(np.flatnonzero(c[:, 0] < 0.5 * (c[:, 0].min() + c[:, 0].max())))
        return m.clip("x", origin=(0, 0, 0), invert=True)

    def show_view(self, *_):
        v = self.view.currentData()
        pl = self.pl
        pl.clear_actors()                                       # clear() would also remove the lights
        pl.remove_legend(render=False)
        line = dict(show_edges=self.mesh_edges.isChecked(), edge_color="#333333", line_width=0.5)
        gold = COLORS["wall_lattice"]

        def add(m, **kw):
            m = self._clipped(m)
            if m.n_cells:
                pl.add_mesh(m, **kw)
        if v == "preview":
            if getattr(self, "_pv", None) is not None:
                add(self._pv, color=gold, **line)
            pl.add_mesh(self._duct(), color="#8fa3b8", opacity=0.18)
        elif v == "surface":
            m = self.s.surface
            for i, n in enumerate(m.names):
                F = m.F[m.Z == i]
                if len(F):
                    part = pv.PolyData(m.V, np.hstack([np.full((len(F), 1), 3), F]).ravel())
                    clear = n not in ("wall_lattice", "inlet", "outlet") and not self.clip.isChecked()
                    add(part, color=COLORS.get(n, "#c9ced6"), opacity=0.35 if clear else 1.0, label=n, **line)
            pl.add_legend(bcolor="white", size=(0.16, 0.14), face="rectangle")
        elif v == "lattice":
            add(self.s.geo.lattice.to_pyvista(), color=gold, **line)
        elif v == "cad":
            add(self.s.geo.lattice.to_pyvista(), color="#b9c4d0", specular=0.3)
            E = self.s.cad["edges"]
            n = E.shape[1]
            con = np.column_stack([np.full(len(E), n), np.arange(len(E) * n).reshape(-1, n)]).ravel()
            ln = self._clipped(pv.PolyData(E.reshape(-1, 3), lines=con))
            mp = pl.add_mesh(ln, color="#1f3550", line_width=1.6).mapper
            mp.SetResolveCoincidentTopologyToPolygonOffset()      # draw the lines in front of the faces
            mp.SetRelativeCoincidentTopologyLineOffsetParameters(0, -400)
        elif v == "volume":
            add(self._vol_grid(), color="#9fc5e8", show_edges=True, edge_color="#333333", line_width=0.4)
        pl.add_axes()
        key = (v == "volume" and self.s.vol["kind"], v in ("lattice", "cad"), tuple(np.round(self._duct().bounds, 3)))
        if getattr(self, "_cam", None) != key:                  # keep the user's view otherwise
            self._cam = key
            self._camera()
        pl.render()

    def _vol_grid(self):
        v = self.s.vol
        if v["kind"] != "tet":
            return v["grid"]
        c = v["cells"]
        return pv.UnstructuredGrid(np.column_stack([np.full(len(c), 4), c]).ravel(), np.full(len(c), 10), v["nodes"])

    def _camera(self):
        self.pl.enable_parallel_projection()
        self.pl.view_vector((1.0, 0.55, 0.6), viewup=(0, 0, 1))
        self.pl.reset_camera()

    def _results(self):
        s, out = self.s, []
        if s.geo is not None:
            m = s.geo.metrics
            out += [f"Geometry      porosity {100 * m['porosity_mesh']:.1f} %, wall {m['wall_thickness_mm']['median']:.2f} mm, "
                    f"largest channel {m['channel_diameter_mm']['max']:.2f} mm, hydraulic diameter "
                    f"{m['hydraulic_diameter_mm']:.2f} mm, surface {m['specific_surface_m2_per_m3']:.0f} m2/m3"]
            out += ["              WARNING: " + w for w in m.get("warnings", ())]
        if s.cad:
            c = s.cad
            dev = max(i["max_deviation_mm"] for i in c["patches"])
            out += [f"Clean CAD     porosity {100 * c['porosity']:.1f} %, {sum(c['faces'].values())} faces, within "
                    f"{1000 * dev:.1f} um of the exact surface, {c['lattice_solids']} lattice and {c['fluid_solids']} "
                    f"fluid solid(s), saved in {os.path.normpath(c['folder'])}"]
            if c["lattice_solids"] > 1:
                out += ["              WARNING: the lattice is in separate pieces, a lower porosity joins them"]
            lost = c.get("closed_pocket_volume_mm3", 0) / c["region_volume_mm3"]
            if lost > 0.01 * c["porosity"]:
                out += [f"              WARNING: {100 * lost / c['porosity']:.0f} % of the open space is closed off and not "
                        f"in fluid.step, the flow sees a porosity of {100 * (c['porosity'] - lost):.1f} %"]
        if s.surface is not None and s.surface_info:
            i = s.surface_info
            head = "STL surface   " if GEOMETRY_ONLY else "Surface mesh  "
            out += [f"{head}{i['triangles']:,} triangles, closed: {'yes' if i['watertight'] else 'NO'}, crossing "
                    f"faces: {i['self_intersections']}, smallest angle {i['min_angle_deg']:.1f} deg, made with: "
                    f"{SURFACE_METHODS[i['method']]}"]
        if s.vol is not None and s.vol_stats:
            out += ["Volume mesh   " + s.vol_stats["summary"]]
            if s.vol_stats.get("note"):
                out += ["              NOTE: " + s.vol_stats["note"]]
            if s.vol_stats.get("warning"):
                out += ["              WARNING: " + s.vol_stats["warning"]]
        self.results.setPlainText("\n".join(out))

    # ------------------------------------------------------------------ log, files
    def _log_any_thread(self, msg):
        job = self.job
        if threading.current_thread() is threading.main_thread() or job is None:
            self.logbox.appendPlainText(str(msg))
        else:
            job.line.emit(str(msg))

    def _open_folder(self):
        self.project()
        os.makedirs(self.s.folder, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(self.s.folder))

    def _pick_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for all files", self.folder.text())
        if d:
            self.folder.setText(os.path.normpath(d))

    def save_project(self):
        f, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save project", os.path.join(self.s.folder, "project.json"),
                                                     "Project (*.json)")
        if f:
            self.project().save(f)

    def open_project(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open project", self.s.folder, "Project (*.json)")
        if f:
            try:
                self.apply_project(Project.load(f))
            except (ValueError, KeyError, TypeError) as e:
                QtWidgets.QMessageBox.warning(self, "Open project", f"This file could not be read: {e}")


def selftest(win, out, fluent=False):
    """Press every button once and save pictures. Used to test the program on a new computer."""
    win.setProperty("quiet", True)
    app = QtWidgets.QApplication.instance()
    win.no_input = NoInput(win)
    app.installEventFilter(win.no_input)
    os.makedirs(out, exist_ok=True)
    win.folder.setText(out)
    ok = []

    def wait():
        while win.job is not None or win.timer.isActive():
            app.processEvents(QtCore.QEventLoop.AllEvents, 50)
            time.sleep(0.01)
        for _ in range(5):
            app.processEvents()

    def shot(n):
        app.processEvents()
        win.pl.screenshot(os.path.join(out, n + "_3d.png"))
        win.grab().save(os.path.join(out, n + "_window.png"))

    def step(n, fn, good):
        fn()
        wait()
        ok.append((n, bool(good())))
        shot(n)
    win.changed()
    wait()
    shot("0_preview")
    step("1_geometry", win.b_geo.click, lambda: win.s.geo is not None)
    step("2_cad", win.b_cad.click, lambda: win.s.cad is not None)
    if GEOMETRY_ONLY:
        step("3_save", win.b_save.click, lambda: os.path.exists(os.path.join(out, "report.json")) and
             os.path.exists(os.path.join(out, "cad", "lattice.step")))
        return _selftest_end(win, out, ok)
    win.surf.setCurrentIndex(win.surf.findData("cad"))
    step("3_surface", win.b_surf.click, lambda: win.s.surface_info.get("method") == "cad")
    if fluent and win.has_fluent:
        win.vtype.setCurrentIndex(win.vtype.findData("fm-poly"))
    win.clip.setChecked(True)
    step("4_volume", win.b_vol.click, lambda: win.s.vol is not None)
    step("5_save", win.b_save.click, lambda: os.path.exists(os.path.join(out, "report.json")))
    return _selftest_end(win, out, ok)


def _selftest_end(win, out, ok):
    with open(os.path.join(out, "selftest.txt"), "w", encoding="utf-8") as fh:
        for n, g in ok:
            fh.write(f"{'PASS' if g else 'FAIL'}  {n}\n")
        fh.write(win.results.toPlainText() + "\n\n" + win.logbox.toPlainText())
    return all(g for _, g in ok)


def main(argv=()):
    argv = list(argv)
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    if hasattr(app.styleHints(), "setColorScheme"):
        app.styleHints().setColorScheme(QtCore.Qt.ColorScheme.Light)
    test = argv[argv.index("--selftest") + 1] if "--selftest" in argv else None
    win = Window(folder=test)
    win.show()
    if test:
        good = selftest(win, os.path.abspath(test), "--fluent" in argv)
        win.close()
        return 0 if good else 1
    return app.exec()
