---
jupytext:
  formats: notebooks//ipynb,md:myst
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.1
kernelspec:
  display_name: Python 3.8
  language: python
  name: python3
---

```{code-cell} ipython3
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('fivethirtyeight')
```

# Computational Mechanics Project #01 - Heat Transfer in Forensic Science

We can use our current skillset for a macabre application. We can predict the time of death based upon the current temperature and change in temperature of a corpse. 

Forensic scientists use Newton's law of cooling to determine the time elapsed since the loss of life, 

$\frac{dT}{dt} = -K(T-T_a)$,

where $T$ is the current temperature, $T_a$ is the ambient temperature, $t$ is the elapsed time in hours, and $K$ is an empirical constant. 

Suppose the temperature of the corpse is 85$^o$F at 11:00 am. Then, 45
min later the temperature is 80$^{o}$F. 

Assume ambient temperature is a constant 65$^{o}$F.

**1.** Use Python to calculate $K$ using a finite difference approximation, $\frac{dT}{dt} \approx \frac{T(t+\Delta t)-T(t)}{\Delta t}$.

```{code-cell} ipython3
T1 = 85    #temperature at 11:00 am (F)
T2 = 80    #temperature 45 min later (F)
Ta = 65    #ambient temperature (F)
dt = 0.75  #time between them, in HOURS

dTdt = (T2 - T1) / dt  #finite difference
#print(dTdt)

#knowing dT/dt, we can get K from the RHS of the Cooling eqn.
#rearrange algebraically to solve for K:
K = -dTdt / (T1 - Ta) 
#note: I used T1 as 'T' here because we step forwards using Finite Difference
#print(K)

print('The rate of cooling is dT/dt = {:5.2f} F/hour'.format(dTdt))
print('The cooling constant is K = {:5.3f} 1/hour'.format(K))
```

**2.** Change your work from problem 1 to create a function that accepts the temperature at two times, ambient temperature, and the time elapsed to return $K$.

```{code-cell} ipython3
def calc_K(T1, T2, Ta, dt):
    '''
    Calculate K in Newton's law of cooling with a finite difference

    Arguments
    ---------
    T1 : temperature at the first time (F)
    T2 : temperature at the second time (F)
    Ta : ambient temperature (F)
    dt : time between T1 and T2 (hours)

    Returns
    -------
    K : empirical constant (1/hour)
    '''
    dTdt = (T2 - T1) / dt
    K = -dTdt / (T1 - Ta)
    return K
```

```{code-cell} ipython3
#now we can call the function above, calc_K():
K = calc_K(T1, T2, Ta, dt)
print('The cooling constant is K = {:5.3f} 1/hour'.format(K))
```

**3.** A first-order thermal system has the following analytical solution, 

$T(t) =T_a+(T(0)-T_a)e^{-Kt}$

where $T(0)$ is the temperature of the corpse at t=0 hours i.e. at the time of discovery and $T_a$ is a constant ambient temperature. 

a. Show that an Euler integration converges to the analytical solution as the time step is decreased. Use the constant $K$ derived above and the initial temperature, T(0) = 85$^o$F. 

b. What is the final temperature as t$\rightarrow\infty$?

c. At what time was the corpse 98.6$^{o}$F? i.e. what was the time of death?

```{code-cell} ipython3
#a

#Defining the analytical solution so we can compare later.
def T_analytical(t, T0, Ta, K):
    '''Analytical solution for Newton's law of cooling

    Arguments
    ---------
    t: time since 11:00 am (hours)
    T0: temperature at t=0 (F)
    Ta: ambient temperature (F)
    K: cooling constant (1/hour)

    Returns
    -------
    T: the temperature at time t (F)'''

    T = Ta + (T0 - Ta) * np.exp(-K*t)
    return T
```

```{code-cell} ipython3
print(T_analytical(0, T1, Ta, K))
print(T_analytical(dt, T1, Ta, K))
```

```{code-cell} ipython3
#Euler
N = 5 #number of time points
t = np.linspace(0,6,N) #0 to 6 hours after 11:00 am

T_numerical = np.zeros(len(t))
T_numerical[0] = T1  #initial condition
for i in range(1,len(t)):
    T_numerical[i] = T_numerical[i-1] + (-K*(T_numerical[i-1]-Ta))*(t[i]-t[i-1])

print(T_numerical)
```

```{code-cell} ipython3
#we can put this Euler calculation in a function for different N values
def cooling(N):
    '''Euler approximation of Newton's law of cooling

    Arguments
    ---------
    N: number of time points between 0 and 6 hours

    Returns
    -------
    T_numerical: the Euler temperatures (F)
    t: the times (hours)'''

    #Euler
    t = np.linspace(0,6,N) #0 to 6 hours after 11:00 am

    T_numerical = np.zeros(len(t))
    T_numerical[0] = T1  #initial condition
    for i in range(1,len(t)):
        T_numerical[i] = T_numerical[i-1] + (-K*(T_numerical[i-1]-Ta))*(t[i]-t[i-1])

    return T_numerical, t
```

```{code-cell} ipython3
#now we can loop thru to plot and look for convergence
for N in [5, 10, 50]:
    T_numerical, t = cooling(N)
    plt.plot(t, T_numerical, 'o-', label=str(N)+' Euler points')

t = np.linspace(0,6,100)
plt.plot(t, T_analytical(t, T1, Ta, K), 'k-', label='analytical')
plt.legend(loc='best')
plt.xlabel('time (hr)')
plt.ylabel('Temperature (deg F)');
```

```{code-cell} ipython3

```

As we can see in the above plot, when we increase N, the number of time points used in the Euler approximation,

the approximation gets closer to the analytical solution.

More points gives us a smaller $\Delta t$. 

The approximation gets closer because Euler assumes the slope is constant across each step, but the real slope changes continuously.

+++

b:

For our formula $T(t) =T_a+(T(0)-T_a)e^{-Kt}$,

As t$\rightarrow\infty$,

The exponential term will quickly drop to zero, leaving us with a constant Ta.

So as time goes to infinity, the body temperature will match the room temperature, 65$^{o}$F.

This intuitively makes sense, I think about it this way:

If you leave something warm like a cup of coffee in a room for too long, it will cool to room temperature.

It can't get any warmer since there's no heat flow into it, and it can't get any colder than the room.


```{code-cell} ipython3
#c:
#if we take T(t)=98.6 and solve the analytical solution for t:
T_body = 98.6
t_death = -np.log((T_body - Ta)/(T1 - Ta)) / K #rearranged analytical soln

print('The time of death is t = {:5.2f} hours from 11:00 am'.format(t_death))

#It's more intuitive to put this in clock time.
clock = 11 + t_death     #time of death in hrs, 24h
minutes = (clock - 9)*60 #the part after (AM, in mins)
print('That is {:2.0f} minutes after 9:00 am'.format(minutes))
```

So we know the person died at around 9:27 AM.

This is of course an estimate, since we assume perfectly constant room temperature, and since we approximated K.
