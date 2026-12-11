# Write RjbRun_<variant>.java from the template RjbRun.java.in. Usage: python3 make_variant.py <variant> [base]
import sys
v = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else "C:/Users/[user]/syngas_ref"
s = open("RjbRun.java.in").read().replace("@CLASS@", "RjbRun_" + v).replace("@VARIANT@", v).replace("@BASE@", base)
open("RjbRun_" + v + ".java", "w").write(s)
