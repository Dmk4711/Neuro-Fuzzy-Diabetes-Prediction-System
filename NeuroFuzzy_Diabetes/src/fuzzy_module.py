import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

def create_fuzzy_system():
    glucose = ctrl.Antecedent(np.arange(0, 200, 1), 'glucose')
    bmi = ctrl.Antecedent(np.arange(0, 50, 1), 'bmi')
    age = ctrl.Antecedent(np.arange(20, 80, 1), 'age')
    risk = ctrl.Consequent(np.arange(0, 1.1, 0.1), 'risk')

    # Membership functions
    glucose['low'] = fuzz.trimf(glucose.universe, [0, 0, 100])
    glucose['medium'] = fuzz.trimf(glucose.universe, [80, 120, 160])
    glucose['high'] = fuzz.trimf(glucose.universe, [140, 200, 200])

    bmi['low'] = fuzz.trimf(bmi.universe, [0, 0, 18])
    bmi['medium'] = fuzz.trimf(bmi.universe, [18, 25, 35])
    bmi['high'] = fuzz.trimf(bmi.universe, [30, 50, 50])

    age['young'] = fuzz.trimf(age.universe, [20, 20, 35])
    age['middle'] = fuzz.trimf(age.universe, [30, 45, 60])
    age['old'] = fuzz.trimf(age.universe, [55, 80, 80])

    risk['low'] = fuzz.trimf(risk.universe, [0, 0, 0.4])
    risk['medium'] = fuzz.trimf(risk.universe, [0.3, 0.5, 0.7])
    risk['high'] = fuzz.trimf(risk.universe, [0.6, 1, 1])

    # Rules
   # In src/fuzzy_module.py

    # ... (keep all the code for Antecedent, Consequent, and Membership Functions)

    # Rules - REPLACE THE OLD RULES WITH THESE
    rule1 = ctrl.Rule(glucose['high'] | bmi['high'], risk['high'])
    rule2 = ctrl.Rule(age['old'] & glucose['high'], risk['high'])
    rule3 = ctrl.Rule(age['old'] & bmi['high'], risk['high'])
    
    rule4 = ctrl.Rule(glucose['medium'] & bmi['medium'], risk['medium'])
    rule5 = ctrl.Rule(age['middle'] & (glucose['medium'] | bmi['medium']), risk['medium'])
    
    rule6 = ctrl.Rule(glucose['low'], risk['low'])
    rule7 = ctrl.Rule(age['young'] & bmi['low'], risk['low'])
    # ----------------------------------------------

    # Update the control system to use the new rules
    risk_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4, rule5, rule6, rule7])
    return ctrl.ControlSystemSimulation(risk_ctrl)