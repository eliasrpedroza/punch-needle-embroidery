# Begin Citation [2a]
"""ROS 2 embroidery operator panel. Run with --preview for an offline UI demo."""
import argparse
import math
import tkinter as tk
from tkinter import ttk, messagebox


PATTERNS = ('line', 'circle', 'square', 'star', 'heart', 'drawing')
SERVICES = {'setup': '/setup', 'initial': '/initial_stitch',
            'run': '/stitch_pattern', 'reset': '/reset'}


class RosBackend:
    """Nonblocking ROS service client; spin only from the Tk event loop."""

    def __init__(self, ros_args):
        import rclpy
        from rclpy.parameter import Parameter
        from rcl_interfaces.srv import SetParametersAtomically
        from std_srvs.srv import Trigger
        self.rclpy = rclpy
        self.Parameter = Parameter
        self.Trigger = Trigger
        self.Select = SetParametersAtomically
        rclpy.init(args=ros_args)
        self.node = rclpy.create_node('embroidery_gui')
        self.clients = {key: self.node.create_client(Trigger, name)
                        for key, name in SERVICES.items()}
        self.clients['select'] = self.node.create_client(
            self.Select, '/select_pattern')

    def call(self, key, values, callback):
        client = self.clients[key]
        if not client.service_is_ready():
            raise RuntimeError(f'Service not available: {client.srv_name}')
        if key == 'select':
            request = self.Select.Request()
            request.parameters = [self.Parameter(name, value=value).to_parameter_msg()
                                  for name, value in values.items()]
        else:
            request = self.Trigger.Request()
        future = client.call_async(request)

        def finished(result):
            try:
                response = result.result()
                if key == 'select':
                    success, msg = response.result.successful, response.result.reason
                else:
                    success, msg = response.success, response.message
            except Exception as exc:
                success, msg = False, str(exc)
            callback(success, msg)
        future.add_done_callback(finished)

    def spin(self):
        self.rclpy.spin_once(self.node, timeout_sec=0.0)

    def close(self):
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class Panel:
    def __init__(self, root, backend=None):
        self.root, self.backend = root, backend
        self.preview = backend is None
        self.state = 'idle'
        self.busy = False
        self.loaded = None
        self.pattern = tk.StringVar(value='line')
        self.size = tk.StringVar(value='50')
        self.x = tk.StringVar(value='0')
        self.y = tk.StringVar(value='0')
        self.angle = tk.StringVar(value='0')
        self.status = tk.StringVar(value='Calibrate fabric Z to begin.')
        root.title('Punch Needle | Operator panel')
        root.geometry('820x650')
        root.minsize(720, 600)
        root.configure(bg='#eaf0f3')
        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('TFrame', background='#eaf0f3')
        style.configure('TLabel', background='#eaf0f3', foreground='#173344', font=('TkDefaultFont', 11))
        style.configure('TButton', padding=9, font=('TkDefaultFont', 11, 'bold'))
        style.configure('Primary.TButton', background='#176b70', foreground='white')
        style.map('Primary.TButton', background=[('disabled','#b4c1c5'),('active','#12575b')])
        main = ttk.Frame(root, padding=22)
        main.pack(fill='both', expand=True)
        ttk.Label(main, text='PUNCH NEEDLE / EMBROIDERY', font=('TkDefaultFont', 20, 'bold')).pack(anchor='w')
        ttk.Label(main, text='OFFLINE PREVIEW — no robot connection' if self.preview else 'LIVE ROS 2 • operator controls').pack(anchor='w', pady=(3,15))
        bar = ttk.Frame(main); bar.pack(fill='x', pady=(0,12))
        self.setup_btn = ttk.Button(bar, text='1   Setup / calibrate Z', command=lambda: self.invoke('setup'))
        self.setup_btn.pack(side='left', fill='x', expand=True, padx=(0,5))
        self.reset_btn = ttk.Button(bar, text='Reset to ready', command=lambda: self.invoke('reset'))
        self.reset_btn.pack(side='left', fill='x', expand=True, padx=(5,0))
        middle = ttk.Frame(main); middle.pack(fill='both', expand=True)
        controls = ttk.Frame(middle); controls.pack(side='left', fill='y', padx=(0,20))
        ttk.Label(controls, text='2   Choose pattern', font=('TkDefaultFont', 14, 'bold')).pack(anchor='w', pady=(0,8))
        self.dropdown = ttk.Combobox(controls, textvariable=self.pattern, values=PATTERNS, state='readonly', width=23)
        self.dropdown.pack(fill='x')
        self.fields = []
        for label, var in [('Size (mm)',self.size),('Center X (mm)',self.x),('Center Y (mm)',self.y),('Rotation (deg)',self.angle)]:
            ttk.Label(controls, text=label).pack(anchor='w', pady=(8,2))
            entry = ttk.Entry(controls, textvariable=var, width=25)
            entry.pack(fill='x'); self.fields.append(entry)
        self.load_btn = ttk.Button(controls, text='Load selected pattern', command=self.select)
        self.load_btn.pack(fill='x', pady=(12,0))
        self.canvas = tk.Canvas(middle, bg='#f9f5ed', highlightthickness=1, highlightbackground='#c5d2d6', width=350, height=310)
        self.canvas.pack(side='left', fill='both', expand=True)
        self.canvas.bind('<Configure>', lambda _: self.draw())
        for var in (self.pattern,self.size,self.x,self.y,self.angle):
            var.trace_add('write', self.changed)
        actions = ttk.Frame(main); actions.pack(fill='x', pady=(15,5))
        self.initial_btn = ttk.Button(actions, text='3   Initial stitch', command=lambda: self.invoke('initial'))
        self.initial_btn.pack(side='left', fill='x', expand=True, padx=(0,5))
        self.run_btn = ttk.Button(actions, text='4   Run pattern', style='Primary.TButton', command=lambda: self.invoke('run'))
        self.run_btn.pack(side='left', fill='x', expand=True, padx=(5,0))
        self.cut_btn = ttk.Button(main, text='Thread cut / ready for next pattern', command=self.cut)
        self.cut_btn.pack(fill='x', pady=(4,10))
        ttk.Label(main, textvariable=self.status, wraplength=735, font=('TkDefaultFont', 11, 'bold')).pack(anchor='w', fill='x')
        ttk.Label(main, text='Use the approved robot safety procedure before handling thread.\nThis GUI is not an emergency stop. Use the physical safety controls.', wraplength=735).pack(anchor='w', pady=(7,0))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.refresh()
        if backend: root.after(20, self.poll)

    def values(self):
        vals = dict(pattern=self.pattern.get(), size=float(self.size.get())/1000,
                    center_x=float(self.x.get())/1000, center_y=float(self.y.get())/1000,
                    rotation_deg=float(self.angle.get()))
        if vals['pattern'] not in PATTERNS or vals['size'] <= 0 or not all(math.isfinite(v) for k,v in vals.items() if k != 'pattern'):
            raise ValueError('Enter finite coordinates, rotation and a positive size.')
        return vals

    def changed(self, *_):
        if self.state == 'loaded':
            self.state = 'ready'; self.loaded = None
            self.status.set('Pattern settings changed. Load the pattern again.')
        self.draw(); self.refresh()

    def draw(self):
        c = self.canvas; c.delete('all')
        w,h = max(c.winfo_width(),1),max(c.winfo_height(),1)
        scale = min(w,h)/140  # schematic 140 mm view, not a workspace boundary
        cx,cy = w/2,h/2
        for v in range(-60,61,10):
            c.create_line(cx+v*scale,0,cx+v*scale,h,fill='#e0ded5')
            c.create_line(0,cy+v*scale,w,cy+v*scale,fill='#e0ded5')
        c.create_line(cx,0,cx,h,fill='#b0b9b6'); c.create_line(0,cy,w,cy,fill='#b0b9b6')
        c.create_text(10,10,anchor='nw',text='SCHEMATIC • 10 mm grid',fill='#53696d')
        try: v=self.values()
        except ValueError: return
        name=v['pattern']; size=v['size']*1000; a=math.radians(v['rotation_deg'])
        if name=='drawing':
            c.create_text(cx,cy,text='CV drawing preview unavailable',fill='#53696d'); return
        if name=='line': pts=[(-.5,0),(.5,0)]
        elif name=='square': pts=[(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5),(-.5,-.5)]
        elif name=='circle': pts=[(.5*math.cos(t*math.tau/64),.5*math.sin(t*math.tau/64)) for t in range(65)]
        elif name=='star': pts=[((.5 if i%2==0 else .2)*math.cos(math.pi/2+i*math.pi/5),(.5 if i%2==0 else .2)*math.sin(math.pi/2+i*math.pi/5)) for i in range(11)]
        else:
            pts=[(16*math.sin(t*math.tau/200)**3/32,(13*math.cos(t*math.tau/200)-5*math.cos(2*t*math.tau/200)-2*math.cos(3*t*math.tau/200)-math.cos(4*t*math.tau/200))/32) for t in range(201)]
            mid=(max(y for _,y in pts)+min(y for _,y in pts))/2
            pts=[(x,y-mid) for x,y in pts]
        flat=[]
        for x,y in pts:
            flat.extend((cx+scale*(v['center_x']*1000+size*(x*math.cos(a)-y*math.sin(a))),cy-scale*(v['center_y']*1000+size*(x*math.sin(a)+y*math.cos(a)))))
        c.create_line(*flat,fill='#176b70',width=3,dash=(5,3))
        px,py=flat[:2]; c.create_oval(px-4,py-4,px+4,py+4,fill='#df8452',outline='')

    def refresh(self):
        enabled=not self.busy and self.state!='error'
        for widget,allowed in [(self.setup_btn,self.state in ('idle','ready','loaded')),(self.reset_btn,self.state in ('ready','loaded')),(self.load_btn,self.state in ('ready','loaded')),(self.initial_btn,self.state=='loaded'),(self.run_btn,self.state=='pierced'),(self.cut_btn,self.state=='finished')]:
            widget.configure(state='normal' if enabled and allowed else 'disabled')
        editable=enabled and self.state in ('idle','ready','loaded')
        self.dropdown.configure(state='readonly' if editable else 'disabled')
        for entry in self.fields: entry.configure(state='normal' if editable else 'disabled')

    def select(self):
        try: values=self.values()
        except ValueError as exc: self.status.set(str(exc)); return
        self.invoke('select',values)

    def invoke(self,key,values=None):
        allowed={'setup':('idle','ready','loaded'),'reset':('ready','loaded'),'select':('ready','loaded'),'initial':('loaded',),'run':('pierced',)}
        if self.busy or self.state not in allowed[key]: return
        if key=='run' and not messagebox.askokcancel('Confirm ready','Confirm thread is prepared, all people are clear, and approved robot operating conditions have been restored.'): return
        if key in ('setup','reset','initial') and not messagebox.askokcancel('Confirm motion','Confirm the needle is clear before travel, all people are clear, and approved robot operating conditions are met.'): return
        self.busy=True; self.refresh(); self.status.set({'setup':'Calibrating fabric…','select':'Loading pattern…','initial':'Executing initial stitch…','run':'Stitching pattern…','reset':'Returning to ready…'}[key])
        def done(ok,msg):
            self.busy=False
            if not ok:
                self.state='error'; self.status.set('Failed: '+(msg or 'Service reported failure')+' | Inspect robot and recover manually.'); self.refresh(); return
            self.state={'setup':'ready','select':'loaded','initial':'pierced','run':'finished','reset':'idle'}[key]
            if key=='select': self.loaded=values.copy()
            elif key in ('setup','reset'): self.loaded=None
            self.status.set({'setup':'Calibration complete. Select a pattern.','select':'Pattern loaded. Ready for initial stitch.','initial':'Initial stitch complete. Follow safe thread preparation procedure.','run':'Pattern complete. Follow safe thread cutting procedure.','reset':'Ready pose reached. Recalibrate before next pattern.'}[key]+(' | '+msg if msg else ''))
            self.refresh()
        try:
            if self.preview: self.root.after(550,lambda:done(True,''))
            else: self.backend.call(key,values,done)
        except Exception as exc:
            self.busy=False; self.status.set(str(exc)); self.refresh()

    def cut(self):
        if self.state!='finished' or self.busy: return
        if messagebox.askokcancel('Thread cut','Confirm thread is detached and the needle is clear for the next operation.'):
            self.state='ready'; self.loaded=None; self.status.set('Ready to load the next pattern.'); self.refresh()

    def poll(self):
        try: self.backend.spin()
        except Exception as exc:
            self.state='error'; self.status.set(f'ROS error: {exc}. Inspect robot; use physical safety controls if needed.'); self.refresh(); return
        self.root.after(20,self.poll)

    def close(self):
        if self.busy:
            messagebox.showwarning('Operation pending','Closing the GUI does not cancel robot motion. Use approved physical controls if needed.'); return
        if self.backend: self.backend.close()
        self.root.destroy()


def main(args=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parsed,ros_args=parser.parse_known_args(args)
    backend=None if parsed.preview else RosBackend(ros_args)
    root=tk.Tk()
    Panel(root,backend)
    root.mainloop()


if __name__=='__main__':
    main()
# End Citation [2a]