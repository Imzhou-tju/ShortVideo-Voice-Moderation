import sys
import os

# Ensure src modules can be imported
sys.path.append(os.getcwd())

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont
from src.gui.modern_window import ModernWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    # Set global font
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    
    window = ModernWindow()
    window.show()
    sys.exit(app.exec_())
