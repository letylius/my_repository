\* Source Pyomo model name=unknown *\

min 
Objective:
+1 c(1)
+1 c(2)
+1 c(3)

s.t.

c_e_Constraint1_:
+1 c(1)
-2 n(1)
+ [
-0.01 n(1) ^ 2
]
= 0

c_e_Constraint2_:
+1 c(2)
-6 n(2)
= 0

c_e_Constraint3_:
+1 c(3)
-7 n(3)
= 0

c_e_Constraint4_:
+1 n(1)
+1 n(2)
+1 n(3)
= 2100

bounds
   -inf <= c(1) <= +inf
   -inf <= c(2) <= +inf
   -inf <= c(3) <= +inf
   0 <= n(1) <= 1000
   0 <= n(2) <= 1000
   0 <= n(3) <= 1000
general
  n(1)
  n(2)
  n(3)
end
