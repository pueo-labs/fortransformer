! Offline single-label decisions. Class numbers are one-based. Token IDs are zero-based.
module ft_decision
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use ft_kinds, only: int32,int64,real32,real64
  use ft_status, only: ft_status_t,ft_status_ok,ft_status_err,ft_is_ok,FT_ERR_INVALID_ARG,FT_ERR_LIMIT
  implicit none
  private
  public :: ft_decision_head_t, ft_decision_result_t, ft_decision_fit, ft_decision_predict, ft_decision_tokens
  integer, parameter :: max_classes=64
  type :: ft_decision_head_t
    private
    real(real64), allocatable :: center(:), weight(:,:), bias(:)
    character(64), allocatable :: names(:)
    logical :: ready=.false.
  end type
  type :: ft_decision_result_t
    integer :: winner=0, selected=0
    character(64) :: label=""
    character(16) :: reason="unscored"
    real(real64), allocatable :: probabilities(:)
    real(real64) :: confidence=0, margin=0, menu_mass=0
  end type
contains

  subroutine validate(names,st)
    character(*),intent(in) :: names(:)
    type(ft_status_t),intent(out) :: st
    integer :: i,j
    st=ft_status_err(FT_ERR_INVALID_ARG,"expected 2 to 64 unique class names")
    if (size(names,kind=int64)<2.or.size(names,kind=int64)>max_classes.or.len(names,kind=int64)>256) return
    do i=1,size(names)
      if (len_trim(names(i))==0.or.len_trim(names(i))>64) return
      do j=1,len_trim(names(i))
        if (iachar(names(i)(j:j))<33.or.iachar(names(i)(j:j))>126) return
      end do
      if (any(names(:i-1)==names(i))) return
    end do
    st=ft_status_ok()
  end subroutine

  pure subroutine normalize(x)
    real(real64),intent(inout) :: x(:)
    real(real64) :: mag
    ! The inputs were finite binary32. Their squared differences fit in binary64.
    mag=sqrt(dot_product(x,x))
    if (mag>0) x=x/mag
  end subroutine

  pure subroutine softmax(z)
    real(real64),intent(inout) :: z(:)
    real(real64) :: peak
    peak=maxval(z)
    z=exp(z-peak)
    z=z/sum(z)
  end subroutine

  ! Minimize mean multiclass log loss plus 0.0005 times squared weight norm.
  ! The feature matrix has one observation per column. No backbone updates.
  subroutine ft_decision_fit(head,x,targets,names,st)
    type(ft_decision_head_t),intent(out) :: head
    real(real32),intent(in) :: x(:,:)
    integer,intent(in) :: targets(:)
    character(*),intent(in) :: names(:)
    type(ft_status_t),intent(out) :: st
    real(real64),allocatable :: features(:,:),grad(:,:),db(:),p(:)
    integer :: d,n,k,i,j,step,rc
    call validate(names,st)
    if (.not.ft_is_ok(st)) return
    st=ft_status_err(FT_ERR_LIMIT,"decision training size exceeds limits")
    if (size(x,1,kind=int64)>16384.or.size(x,2,kind=int64)>4096) return
    d=size(x,1)
    n=size(x,2)
    k=size(names)
    if (int(d,int64)*n*k>8388608_int64) return
    st=ft_status_err(FT_ERR_INVALID_ARG,"invalid training data or missing class")
    if (d==0.or.n<k.or.size(targets,kind=int64)/=n) return
    if (any(targets<1).or.any(targets>k).or..not.all(ieee_is_finite(x))) return
    do j=1,k
      if (.not.any(targets==j)) return
    end do
    allocate(head%center(d),head%weight(d,k),head%bias(k),head%names(k), &
      features(d,n),grad(d,k),db(k),p(k),stat=rc)
    if (rc/=0) then
      st=ft_status_err(FT_ERR_LIMIT,"could not allocate decision head")
      return
    end if
    head%names=names
    features=real(x,real64)
    head%center=sum(features,dim=2)/real(n,real64)
    do i=1,n
      features(:,i)=features(:,i)-head%center
      call normalize(features(:,i))
    end do
    head%weight=0
    head%bias=0
    do step=1,160
      grad=0
      db=0
      do i=1,n
        do j=1,k
          p(j)=dot_product(head%weight(:,j),features(:,i))+head%bias(j)
        end do
        call softmax(p)
        p(targets(i))=p(targets(i))-1
        db=db+p
        do j=1,k
          grad(:,j)=grad(:,j)+p(j)*features(:,i)
        end do
      end do
      head%weight=head%weight-(grad/real(n,real64)+0.001_real64*head%weight)
      head%bias=head%bias-db/real(n,real64)
    end do
    head%ready=.true.
    st=ft_status_ok()
  end subroutine

  ! Output label stays empty on abstention. The top candidate is still available for auditing.
  subroutine select_class(z,names,mass,on_menu,result,st,min_prob,min_margin,min_mass)
    real(real64),intent(in) :: z(:),mass
    character(*),intent(in) :: names(:)
    logical,intent(in) :: on_menu
    type(ft_decision_result_t),intent(out) :: result
    type(ft_status_t),intent(out) :: st
    real(real64),intent(in),optional :: min_prob,min_margin,min_mass
    real(real64) :: limits(3),runner
    integer :: i
    limits=[0.60_real64,0.15_real64,0.50_real64]
    if (present(min_prob)) limits(1)=min_prob
    if (present(min_margin)) limits(2)=min_margin
    if (present(min_mass)) limits(3)=min_mass
    st=ft_status_err(FT_ERR_INVALID_ARG,"thresholds must be finite probabilities")
    if (.not.all(ieee_is_finite(limits))) return
    if (any(limits<0).or.any(limits>1)) return
    result%probabilities=z
    call softmax(result%probabilities)
    result%menu_mass=mass
    result%winner=maxloc(result%probabilities,dim=1)
    result%confidence=result%probabilities(result%winner)
    runner=0
    do i=1,size(z)
      if (i/=result%winner) runner=max(runner,result%probabilities(i))
    end do
    result%margin=result%confidence-runner
    if (.not.on_menu) then
      result%reason="outside-menu"
    else if (mass<limits(3)) then
      result%reason="low-mass"
    else if (result%margin<=0.or.result%margin<limits(2)) then
      result%reason="ambiguous"
    else if (result%confidence<limits(1)) then
      result%reason="low-confidence"
    else
      result%selected=result%winner
      result%label=names(result%selected)
      result%reason="selected"
    end if
    st=ft_status_ok()
  end subroutine

  subroutine ft_decision_predict(head,x,result,st,min_prob,min_margin)
    type(ft_decision_head_t),intent(in) :: head
    real(real32),intent(in) :: x(:)
    type(ft_decision_result_t),intent(out) :: result
    type(ft_status_t),intent(out) :: st
    real(real64),intent(in),optional :: min_prob,min_margin
    real(real64) :: z(max_classes)
    real(real64),allocatable :: v(:)
    integer :: j,k
    st=ft_status_err(FT_ERR_INVALID_ARG,"unfitted head or invalid feature vector")
    if (.not.head%ready) return
    if (size(x,kind=int64)/=size(head%center)) return
    if (.not.all(ieee_is_finite(x))) return
    v=real(x,real64)-head%center
    call normalize(v)
    k=size(head%names)
    do j=1,k
      z(j)=dot_product(head%weight(:,j),v)+head%bias(j)
    end do
    call select_class(z(:k),head%names,1.0_real64,.true.,result,st,min_prob,min_margin)
  end subroutine

  ! Score one-token answer codes from an ordinary causal language model.
  ! A confident conditional distribution can hide almost zero menu mass.
  subroutine ft_decision_tokens(logits,ids,names,result,st,min_prob,min_margin,min_mass)
    real(real32),intent(in) :: logits(:)
    integer(int32),intent(in) :: ids(:)
    character(*),intent(in) :: names(:)
    type(ft_decision_result_t),intent(out) :: result
    type(ft_status_t),intent(out) :: st
    real(real64),intent(in),optional :: min_prob,min_margin,min_mass
    real(real64) :: z(max_classes),total,peak,mass
    logical :: on_menu
    integer :: i,k
    call validate(names,st)
    if (.not.ft_is_ok(st)) return
    st=ft_status_err(FT_ERR_INVALID_ARG,"expected distinct vocabulary IDs and finite logits")
    k=size(names)
    if (size(ids,kind=int64)/=k.or.size(logits,kind=int64)>=huge(1)) return
    if (any(ids<0).or.any(ids>=size(logits))) return
    if (.not.all(ieee_is_finite(logits))) return
    do i=1,k
      if (any(ids(:i-1)==ids(i))) return
      z(i)=real(logits(ids(i)+1),real64)
    end do
    peak=real(maxval(logits),real64)
    total=0
    on_menu=.true.
    do i=1,size(logits)
      total=total+exp(real(logits(i),real64)-peak)
      if (real(logits(i),real64)>=peak) then
        if (.not.any(ids==i-1)) on_menu=.false.
      end if
    end do
    mass=min(1.0_real64,sum(exp(z(:k)-peak))/total)
    call select_class(z(:k),names,mass,on_menu,result,st,min_prob,min_margin,min_mass)
  end subroutine
end module ft_decision
