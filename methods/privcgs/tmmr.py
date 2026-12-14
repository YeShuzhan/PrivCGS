class MethodBoundary(RuntimeError):
 def __init__(self,report):self.report=report;super().__init__(report['reason'])
