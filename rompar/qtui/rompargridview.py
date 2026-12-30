from PyQt5.QtCore import Qt, QPointF, pyqtSignal
from PyQt5 import QtWidgets

class RomparGridView(QtWidgets.QGraphicsView):
    """Signal sends the QPointF(x,y) position of Left mouse clicks on the
    scene, as well as the keyboard modifiers."""
    sceneLeftClicked = pyqtSignal(QPointF, int, name='sceneLeftClicked')

    """Signal sends the QPointF(x,y) position of Right mouse clicks on the
    scene, as well as the keyboard modifiers."""
    sceneRightClicked = pyqtSignal(QPointF, int, name='sceneRightClicked')

    def wheelEvent(self, event):
        """Support Ctrl+Wheel cursor-anchored zoom while preserving normal wheel scrolling."""
        if event.modifiers() & Qt.ControlModifier:
            delta = event.angleDelta().y()
            if delta != 0:
                factor = 1.15 if delta > 0 else (1.0 / 1.15)
                cur_scale = self.transform().m11()
                new_scale = cur_scale * factor
                if 0.05 <= new_scale <= 32.0:
                    old_anchor = self.transformationAnchor()
                    self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
                    self.scale(factor, factor)
                    self.setTransformationAnchor(old_anchor)
            event.accept()
            return
        super(RomparGridView, self).wheelEvent(event)

    def mousePressEvent(self, event):
        """Dispatch a signal when right and left clicks occur in the display reion"""
        if event.button() == Qt.LeftButton:
            qimg_xy = self.mapToScene(event.pos())
            if 0 <= qimg_xy.x() < self.scene().width() and\
               0 <= qimg_xy.y() < self.scene().height():
                self.sceneLeftClicked.emit(qimg_xy, event.modifiers())
                return
        elif event.button() == Qt.RightButton:
            qimg_xy = self.mapToScene(event.pos())
            if 0 <= qimg_xy.x() < self.scene().width() and\
               0 <= qimg_xy.y() < self.scene().height():
                self.sceneRightClicked.emit(qimg_xy, event.modifiers())
                return

        super(RomparGridView, self).mousePressEvent(event)
